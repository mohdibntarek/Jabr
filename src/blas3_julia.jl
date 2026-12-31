# Pure-Julia dense BLAS-3 kernels (zero external dependencies).
#
# Row-major flat buffers with explicit leading dimensions (`ld` in elements).
# Float32/Float64 (and ComplexF32/ComplexF64) use packed Goto/BLIS-style
# blocking and register-shaped microkernels. Other scalar types (and strided
# buffers) use a generic scalar fallback with the same row-major API and no
# precision conversion.

module JuliaBlas3

export Workspace,
    gemm!,
    gemm_nn!,
    gemm_nt!,
    gemm_tn!,
    gemm_tt!,
    syrk!,
    syrk_lower!,
    syrk_upper!,
    syr2k!,
    herk!,
    her2k!,
    symm!,
    hemm!,
    trmm!,
    trsm!,
    trsm_lower!,
    trsm_upper!

const _HAS_AVX512 = Ref(false)
function __init__()
    _HAS_AVX512[] = false
    if Sys.ARCH === :x86_64
        # AVX512F/DQ/VL feature ids from Julia's features_h.jl (1.12).
        f = ccall(:jl_test_cpu_feature, Bool, (UInt32,), UInt32(80))
        dq = ccall(:jl_test_cpu_feature, Bool, (UInt32,), UInt32(81))
        vl = ccall(:jl_test_cpu_feature, Bool, (UInt32,), UInt32(95))
        _HAS_AVX512[] = f && dq && vl
    end
end

const RealFloat = Union{Float32,Float64}
const ComplexFloat = Union{Complex{Float32},Complex{Float64}}
const FastFloat = Union{RealFloat,ComplexFloat}

# ---------------------------------------------------------------------------
# Blocking and microkernel parameters
# ---------------------------------------------------------------------------

# Blocking is per element type (`_mr/_nr/_kc/_mc/_nc(T)` below). These are
# fixed tables (unlike Zig, they are not derived from the host's cache sizes)
# tuned for large-L2/L3 x86 parts: the packed A block (MC*KC) targets L2 and
# the packed B panel (KC*NC) targets L3. A Float64 workspace therefore holds
# roughly 20 MB of packing buffers; reuse it.
const NB_TRSM = 64
const NB_TRSM_R = 16
const TRSM_LEAF = 64
const TRSM_REC_MIN = 1536
# Below this many multiply-adds, threaded calls run serially.
const _MIN_THREAD_WORK = 1 << 17

@inline _align_up(x::Int, a::Int) = cld(x, a) * a

@inline _is_real_simd(::Type{T}) where {T} = T === Float32 || T === Float64

# `(pr, pi)` with `1/(dr + im*di) == pr - im*pi`, by Smith's ratio method so a
# tiny or huge complex TRSM diagonal does not overflow/underflow `dr^2 + di^2`.
# Limit: for |d| within about 2x of floatmax, `den` can still overflow (giving
# 0), and above ~2^1022 the reciprocal is subnormal and loses precision.
@inline function _crecip_parts(dr::R, di::R) where {R<:AbstractFloat}
    if abs(di) <= abs(dr)
        r = di / dr
        den = dr + di * r
        return (inv(den), r / den)
    else
        r = dr / di
        den = di + dr * r
        return (r / den, inv(den))
    end
end
@inline _is_complex_fast(::Type{T}) where {T} =
    T === Complex{Float32} || T === Complex{Float64}
@inline _use_simd(::Type{T}) where {T} = _is_real_simd(T)
@inline _use_packed(::Type{T}) where {T} = _is_real_simd(T) || _is_complex_fast(T)

@inline _mr(::Type{Float64}) = 4
@inline _mr(::Type{Float32}) = 6
@inline _mr(::Type{Complex{Float64}}) = 3
@inline _mr(::Type{Complex{Float32}}) = 3

@inline _vw(::Type{Float64}) = 4
@inline _vw(::Type{Float32}) = 8
@inline _rvw(::Type{Complex{Float64}}) = 4
@inline _rvw(::Type{Complex{Float32}}) = 8
@inline _nrv(::Type{Float64}) = 3
@inline _nrv(::Type{Float32}) = 2
@inline _nr(::Type{Float64}) = 12
@inline _nr(::Type{Float32}) = 16
@inline _nr(::Type{Complex{Float64}}) = 4
@inline _nr(::Type{Complex{Float32}}) = 8

@inline _kunroll(::Type{Float64}) = 8
@inline _kunroll(::Type{Float32}) = 4
@inline _kunroll(::Type{Complex{Float64}}) = 4
@inline _kunroll(::Type{Complex{Float32}}) = 4

@inline _kc(::Type{Float64}) = 256
@inline _kc(::Type{Float32}) = 256
@inline _kc(::Type{Complex{Float64}}) = 256
@inline _kc(::Type{Complex{Float32}}) = 256
@inline _mc(::Type{Float64}) = 480
@inline _mc(::Type{Float32}) = 960
@inline _mc(::Type{Complex{Float64}}) = 240
@inline _mc(::Type{Complex{Float32}}) = 639
@inline _nc(::Type{Float64}) = 4080
@inline _nc(::Type{Float32}) = 4080
@inline _nc(::Type{Complex{Float64}}) = 2040
@inline _nc(::Type{Complex{Float32}}) = 4080

# Packing writes whole MR-row / NR-column groups, so the cache blocks must
# be multiples of the register tile (Zig checks the same at comptime).
for T in (Float32, Float64, ComplexF32, ComplexF64)
    _mc(T) % _mr(T) == 0 || error("blocking: _mc($T) must be a multiple of _mr($T)")
    _nc(T) % _nr(T) == 0 || error("blocking: _nc($T) must be a multiple of _nr($T)")
end

# Row block for full real GEMM using packed B panels with A read directly
# from the row-major source. Keeping this block small keeps the source-A row
# slices in L2 (much smaller than the fully packed A block).
@inline _mc_bpack(::Type{Float64}) = 64
@inline _mc_bpack(::Type{Float32}) = 144
# Very tall outputs use smaller row blocks to bound the A-block cache footprint.
@inline function _mc_bpack(::Type{T}, m::Int) where {T}
    if m > 1024
        T === Float64 && return 24
        T === Float32 && return 48
    end
    return _mc_bpack(T)
end
# Packed-B/direct-A full GEMM: pack a deeper K panel so C is updated in
# fewer passes; the N block is about half NC, rounded up to 4*NR (so
# power-of-two sizes such as 2048 fit in one block), and the workspace
# accounts for the deeper panel.
@inline _kc_bpack(::Type{T}) where {T<:Union{Float64,Float32}} = 2 * _kc(T)
@inline _nc_bpack(::Type{T}) where {T<:Union{Float64,Float32}} =
    _align_up(cld(_nc(T), 2), 4 * _nr(T))
const _BPACK_MIN_STRIPS = 4

@inline _kcp(::Type{T}) where {T} = _align_up(_kc(T), _kunroll(T))
@inline _b_need_packed(::Type{T}, mt::Int) where {T} = Base.checked_mul(
    _kcp(T), max(_nc(T) + 2 * mt * _nr(T), Base.checked_mul(mt, _tri_segcols(T)))
)
@inline _b_need(::Type{T}, mt::Int) where {T} =
    if _use_packed(T) && _is_real_simd(T)
        max(
            _b_need_packed(T, mt),
            Base.checked_mul(
                _kc_bpack(T), Base.checked_add(_nc_bpack(T), Base.checked_mul(mt, _nr(T)))
            ),
        )
    else
        _b_need_packed(T, mt)
    end
@inline _tri_segcols(::Type{T}) where {T} = _align_up(NB_TRSM, _nr(T))

@inline _real_type(::Type{T}) where {T} = real(T)

@inline _padd(p::Ptr{T}, n::Integer) where {T} = p + n * sizeof(T)

@inline _vload(::Val{N}, p::Ptr{T}) where {N,T} = unsafe_load(Ptr{NTuple{N,T}}(p))
@inline function _vstore!(::Val{N}, p::Ptr{T}, v::NTuple{N,T}) where {N,T}
    unsafe_store!(Ptr{NTuple{N,T}}(p), v)
    return nothing
end
@inline _vzero(::Val{N}, ::Type{T}) where {N,T} = ntuple(_ -> zero(T), Val(N))
@inline _vadd(a::NTuple, b::NTuple) = ntuple(i -> a[i] + b[i], length(a))
# Multiply-add with a fixed rounding: fused when the CPU has FMA, otherwise
# unfused. `muladd` lets LLVM decide per call site, so full SIMD tiles, edge
# tiles and scalar tails could round differently, making results depend on
# how work is split across threads.
@inline _fmac(a::T, b::T, c::T) where {T<:Union{Float32,Float64}} =
    Core.Intrinsics.have_fma(T) ? fma(a, b, c) : a * b + c
@inline function _fmac(
    a::Complex{T}, b::Complex{T}, c::Complex{T}
) where {T<:Union{Float32,Float64}}
    ar, ai, br, bi = reim(a)..., reim(b)...
    return Complex(
        _fmac(-ai, bi, _fmac(ar, br, real(c))), _fmac(ai, br, _fmac(ar, bi, imag(c)))
    )
end
@inline _fmac(a, b, c) = muladd(a, b, c)

@inline _vmuladd(a::T, v::NTuple{N,T}, c::NTuple{N,T}) where {N,T} =
    ntuple(i -> _fmac(a, v[i], c[i]), Val(N))
@inline _vsub(a::NTuple, b::NTuple) = ntuple(i -> a[i] - b[i], length(a))
@inline _vscale(a::T, v::NTuple{N,T}) where {N,T} = ntuple(i -> a * v[i], Val(N))
@inline _vdiv(v::NTuple{N,T}, d::T) where {N,T} = ntuple(i -> v[i] / d, Val(N))

@inline _cj(x::Real) = x
@inline _cj(x) = conj(x)
@inline _project_real(x::Complex) = complex(real(x))
@inline _project_real(x::Real) = x
@inline _project_real(x) = (x + conj(x)) / 2

# The packed path works on raw host pointers and assumes unit-stride memory.
# Only `Vector`s and unit-stride views of `Array`s qualify; anything else
# (strided views, device arrays, other `AbstractVector`s) takes the generic path.
@inline _unit_stride(x::Vector) = true
@inline _unit_stride(x::SubArray{<:Any,1,<:Array}) =
    x isa StridedVector && stride(x, 1) == 1
# Layout matrices (`Jabr.Julia.LayoutMatrix`) pass views of their `Memory`.
@inline _unit_stride(x::Memory) = true
@inline _unit_stride(x::SubArray{<:Any,1,<:Memory}) =
    x isa StridedVector && stride(x, 1) == 1
@inline _unit_stride(x::AbstractVector) = false

@inline _threadsafe_writes(C::AbstractVector) = C isa StridedArray
@inline _use_packed(::Type{T}, xs::AbstractVector...) where {T} =
    _use_packed(T) && all(_unit_stride, xs)
@inline _use_packed(::Type{T}, x1::AbstractVector, x2::AbstractVector) where {T} =
    _use_packed(T) && _unit_stride(x1) && _unit_stride(x2)
@inline _use_packed(
    ::Type{T}, x1::AbstractVector, x2::AbstractVector, x3::AbstractVector
) where {T} = _use_packed(T) && _unit_stride(x1) && _unit_stride(x2) && _unit_stride(x3)
@inline _use_packed(
    ::Type{T},
    x1::AbstractVector,
    x2::AbstractVector,
    x3::AbstractVector,
    x4::AbstractVector,
    x5::AbstractVector,
) where {T} =
    _use_packed(T) &&
    _unit_stride(x1) &&
    _unit_stride(x2) &&
    _unit_stride(x3) &&
    _unit_stride(x4) &&
    _unit_stride(x5)

@inline function _overlap(a::Vector, b::Vector)
    (isempty(a) || isempty(b)) && return false
    pa, pb = UInt(pointer(a)), UInt(pointer(b))
    return pa < pb + sizeof(b) && pb < pa + sizeof(a)
end

# Workspace buffers are private scratch space: don't resize them, and don't
# share them between workspaces used concurrently.
struct Workspace{T}
    a::Vector{T}
    b::Vector{T}
    max_threads::Int
    a_per_thread::Int
    b_required::Int

    function Workspace{T}(a::Vector{T}, b::Vector{T}, max_threads::Integer) where {T}
        mt = Int(max_threads)
        mt >= 1 || throw(ArgumentError("max_threads must be >= 1"))
        aper = 0
        bneed = 0
        if _use_packed(T)
            aper = try
                Base.checked_mul(_mc(T), _kcp(T))
            catch
                throw(OverflowError("workspace size overflow"))
            end
            aneed = try
                Base.checked_mul(mt, aper)
            catch
                throw(OverflowError("workspace size overflow"))
            end
            length(a) >= aneed ||
                throw(ArgumentError("workspace A buffer too small for max_threads=$mt"))
            bneed = try
                _b_need(T, mt)
            catch
                throw(OverflowError("workspace size overflow"))
            end
            length(b) >= bneed ||
                throw(ArgumentError("workspace B buffer too small for max_threads=$mt"))
            _overlap(a, b) &&
                throw(ArgumentError("workspace A and B buffers must not overlap"))
        end
        return new{T}(a, b, mt, aper, bneed)
    end
end

"""
    Workspace(T, max_threads=1)

Reusable packing buffers for kernels on element type `T`, sized for calls with
up to `max_threads` threads. For `Float32`/`Float64`/`ComplexF32`/`ComplexF64`
this allocates one packed-A block per thread (`_mc(T) * _kc(T)` elements,
about 2.4 MB for `Float64`) plus a shared packed-B buffer of
`_b_need(T, max_threads)` elements (the packed-B/direct-A path needs a
slightly larger buffer for its deeper K panel), so create it once and reuse it. Generic element types allocate
nothing. A workspace serves one kernel call at a time.
"""
function Workspace(::Type{T}, max_threads::Integer=1) where {T}
    mt = max(1, Int(max_threads))
    if _use_packed(T)
        aneed = try
            Base.checked_mul(mt, Base.checked_mul(_mc(T), _kcp(T)))
        catch
            throw(OverflowError("workspace size overflow"))
        end
        bneed = try
            _b_need(T, mt)
        catch
            throw(OverflowError("workspace size overflow"))
        end
        a = Vector{T}(undef, aneed)
        b = Vector{T}(undef, bneed)
    else
        a = T[]
        b = T[]
    end
    return Workspace{T}(a, b, mt)
end

function _resolve_threads(ws::Workspace{T}, threads::Integer) where {T}
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    threads <= ws.max_threads ||
        throw(ArgumentError("workspace max_threads=$(ws.max_threads) < requested $threads"))
    nt = min(Int(threads), ws.max_threads, Threads.nthreads())
    if _use_packed(T)
        (length(ws.a) >= nt * ws.a_per_thread && length(ws.b) >= ws.b_required) ||
            throw(ArgumentError("workspace buffers were resized below their required size"))
    end
    return nt
end

# ---------------------------------------------------------------------------
# Dimension checks
# ---------------------------------------------------------------------------

@inline function _fits(buf, rows::Int, ld::Int, cols::Int)
    # Widened arithmetic avoids overflow without the duplicate multiply LLVM
    # emitted for `mul_with_overflow` in this hot validation path.
    # Callers test the dimensions positive first; reject anything else
    # explicitly rather than let the UInt128 conversion throw InexactError.
    (rows >= 1 && ld >= 1 && cols >= 1) ||
        throw(ArgumentError("_fits needs positive rows, ld and cols"))
    need = UInt128(rows - 1) * UInt128(ld) + UInt128(cols)
    return need <= UInt128(length(buf))
end

@inline function _trans_code(c::Char)
    (c == 'N' || c == 'n') && return 0
    (c == 'T' || c == 't') && return 1
    (c == 'C' || c == 'c') && return 2
    throw(ArgumentError("invalid transpose option '$c' (expected 'N', 'T', or 'C')"))
end

@inline function _check_gemm_trans(C, ldc, A, lda, B, ldb, m, n, k, ta::Int, tb::Int)
    Base.require_one_based_indexing(C, A, B)
    (m >= 0 && n >= 0 && k >= 0) || throw(ArgumentError("negative GEMM dimension"))
    ldc >= max(n, 1) || throw(DimensionMismatch("ldc must be >= n"))
    arows, acols = ta == 0 ? (m, k) : (k, m)
    brows, bcols = tb == 0 ? (k, n) : (n, k)
    lda >= max(acols, 1) ||
        throw(DimensionMismatch("lda must be >= $(ta == 0 ? "k" : "m")"))
    ldb >= max(bcols, 1) ||
        throw(DimensionMismatch("ldb must be >= $(tb == 0 ? "n" : "k")"))
    if m > 0 && n > 0
        _fits(C, m, ldc, n) || throw(DimensionMismatch("C buffer too small"))
    end
    if m > 0 && k > 0
        _fits(A, arows, lda, acols) || throw(DimensionMismatch("A buffer too small"))
    end
    if k > 0 && n > 0
        _fits(B, brows, ldb, bcols) || throw(DimensionMismatch("B buffer too small"))
    end
    return nothing
end

@inline function _check_syrk_trans(C, ldc, A, lda, n, k, tr::Int)
    Base.require_one_based_indexing(C, A)
    (n >= 0 && k >= 0) || throw(ArgumentError("negative rank-k dimension"))
    ldc >= max(n, 1) || throw(DimensionMismatch("ldc must be >= n"))
    arows, acols = tr == 0 ? (n, k) : (k, n)
    lda >= max(acols, 1) ||
        throw(DimensionMismatch("lda must be >= $(tr == 0 ? "k" : "n")"))
    if n > 0
        _fits(C, n, ldc, n) || throw(DimensionMismatch("C buffer too small"))
        if k > 0
            _fits(A, arows, lda, acols) || throw(DimensionMismatch("A buffer too small"))
        end
    end
    return nothing
end

@inline function _check_syr2k_trans(C, ldc, A, lda, B, ldb, n, k, tr::Int)
    Base.require_one_based_indexing(C, A, B)
    (n >= 0 && k >= 0) || throw(ArgumentError("negative rank-2k dimension"))
    ldc >= max(n, 1) || throw(DimensionMismatch("ldc must be >= n"))
    arows, acols = tr == 0 ? (n, k) : (k, n)
    lda >= max(acols, 1) ||
        throw(DimensionMismatch("lda must be >= $(tr == 0 ? "k" : "n")"))
    ldb >= max(acols, 1) ||
        throw(DimensionMismatch("ldb must be >= $(tr == 0 ? "k" : "n")"))
    if n > 0
        _fits(C, n, ldc, n) || throw(DimensionMismatch("C buffer too small"))
        if k > 0
            _fits(A, arows, lda, acols) || throw(DimensionMismatch("A buffer too small"))
            _fits(B, arows, ldb, acols) || throw(DimensionMismatch("B buffer too small"))
        end
    end
    return nothing
end

@inline function _check_symm(C, ldc, A, lda, B, ldb, m, n; side_left::Bool)
    Base.require_one_based_indexing(C, A, B)
    (m >= 0 && n >= 0) || throw(ArgumentError("negative matrix dimension"))
    ldc >= max(n, 1) || throw(DimensionMismatch("ldc must be >= n"))
    ldb >= max(n, 1) || throw(DimensionMismatch("ldb must be >= n"))
    adim = side_left ? m : n
    lda >= max(adim, 1) ||
        throw(DimensionMismatch("lda must be >= $(side_left ? "m" : "n")"))
    if m > 0 && n > 0
        _fits(C, m, ldc, n) || throw(DimensionMismatch("C buffer too small"))
        _fits(B, m, ldb, n) || throw(DimensionMismatch("B buffer too small"))
    end
    if adim > 0
        _fits(A, adim, lda, adim) || throw(DimensionMismatch("A buffer too small"))
    end
    return nothing
end

@inline function _check_tri(X, ldx, A, lda, m, n; side_left::Bool)
    Base.require_one_based_indexing(X, A)
    (m >= 0 && n >= 0) || throw(ArgumentError("negative triangular dimension"))
    ldx >= max(n, 1) || throw(DimensionMismatch("ldx must be >= n"))
    adim = side_left ? m : n
    lda >= max(adim, 1) ||
        throw(DimensionMismatch("lda must be >= $(side_left ? "m" : "n")"))
    if m > 0 && n > 0
        _fits(X, m, ldx, n) || throw(DimensionMismatch("X buffer too small"))
    end
    if adim > 0
        _fits(A, adim, lda, adim) || throw(DimensionMismatch("A buffer too small"))
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Scaling helpers
# ---------------------------------------------------------------------------

function _scale_full!(::Type{T}, C::Ptr{T}, ldc::Int, m::Int, n::Int, beta::T) where {T}
    beta == one(T) && return nothing
    @inbounds for i in 0:(m - 1)
        row = _padd(C, i * ldc)
        if beta == zero(T)
            for j in 0:(n - 1)
                unsafe_store!(row, zero(T), j + 1)
            end
        else
            for j in 0:(n - 1)
                unsafe_store!(row, beta * unsafe_load(row, j + 1), j + 1)
            end
        end
    end
    return nothing
end

function _scale_tri!(::Type{T}, C::Ptr{T}, ldc::Int, n::Int, beta::T, upper::Bool) where {T}
    beta == one(T) && return nothing
    @inbounds for i in 0:(n - 1)
        row = _padd(C, i * ldc)
        j0, j1 = upper ? (i, n - 1) : (0, i)
        if beta == zero(T)
            for j in j0:j1
                unsafe_store!(row, zero(T), j + 1)
            end
        else
            for j in j0:j1
                unsafe_store!(row, beta * unsafe_load(row, j + 1), j + 1)
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Packing (row-major panels)
# ---------------------------------------------------------------------------

@inline function _pack_a_general!(
    ::Type{T},
    ap::Ptr{T},
    a::Ptr{T},
    lda::Int,
    ic::Int,
    mc::Int,
    pc::Int,
    kc::Int,
    alpha::T,
    kcp::Int,
    trans::Bool,
    conjf::Bool,
) where {T}
    MRv = _mr(T)
    VW = _use_simd(T) ? _vw(T) : 1
    aone = alpha == one(T)
    if _use_simd(T) && trans
        r = 0
        while r + VW <= mc
            kk = 0
            while kk + VW <= kc
                src = _padd(a, (pc + kk) * lda + ic + r)
                dst = _padd(ap, r * kcp + kk)
                if T === Float64
                    _transpose4x4_f64!(src, lda * 8, dst, kcp * 8)
                else
                    _transpose8x8_f32!(src, lda * 4, dst, kcp * 4)
                end
                kk += VW
            end
            for i in 0:(VW - 1)
                dstrow = _padd(ap, (r + i) * kcp)
                for k2 in kk:(kc - 1)
                    unsafe_store!(
                        dstrow, unsafe_load(_padd(a, (pc + k2) * lda + ic + r + i)), k2 + 1
                    )
                end
            end
            if !aone
                for i in 0:(VW - 1)
                    dstrow = _padd(ap, (r + i) * kcp)
                    k2 = 0
                    while k2 + VW <= kc
                        _vstore!(
                            Val(VW),
                            _padd(dstrow, k2),
                            _vscale(alpha, _vload(Val(VW), _padd(dstrow, k2))),
                        )
                        k2 += VW
                    end
                    while k2 < kc
                        unsafe_store!(dstrow, alpha * unsafe_load(dstrow, k2 + 1), k2 + 1)
                        k2 += 1
                    end
                end
            end
            r += VW
        end
        while r < mc
            dstrow = _padd(ap, r * kcp)
            for k2 in 0:(kc - 1)
                v = unsafe_load(_padd(a, (pc + k2) * lda + ic + r))
                unsafe_store!(dstrow, aone ? v : alpha * v, k2 + 1)
            end
            r += 1
        end
        for rr in 0:(mc - 1)
            dstrow = _padd(ap, rr * kcp)
            for k2 in kc:(kcp - 1)
                unsafe_store!(dstrow, zero(T), k2 + 1)
            end
        end
        return nothing
    end
    ir = 0
    while ir < mc
        rows = min(MRv, mc - ir)
        base = (div(ir, MRv)) * MRv * kcp
        for i in 0:(MRv - 1)
            dst = _padd(ap, base + i * kcp)
            if i < rows
                if !trans && !conjf
                    src = _padd(a, (ic + ir + i) * lda + pc)
                    kk = 0
                    if _use_simd(T)
                        if aone
                            while kk + VW <= kc
                                _vstore!(
                                    Val(VW), _padd(dst, kk), _vload(Val(VW), _padd(src, kk))
                                )
                                kk += VW
                            end
                        else
                            while kk + VW <= kc
                                _vstore!(
                                    Val(VW),
                                    _padd(dst, kk),
                                    _vscale(alpha, _vload(Val(VW), _padd(src, kk))),
                                )
                                kk += VW
                            end
                        end
                    end
                    while kk < kc
                        v = unsafe_load(src, kk + 1)
                        unsafe_store!(dst, aone ? v : alpha * v, kk + 1)
                        kk += 1
                    end
                elseif !trans
                    src = _padd(a, (ic + ir + i) * lda + pc)
                    for kk in 0:(kc - 1)
                        v = _cj(unsafe_load(src, kk + 1))
                        unsafe_store!(dst, aone ? v : alpha * v, kk + 1)
                    end
                elseif !conjf
                    for kk in 0:(kc - 1)
                        v = unsafe_load(_padd(a, (pc + kk) * lda + ic + ir + i))
                        unsafe_store!(dst, aone ? v : alpha * v, kk + 1)
                    end
                else
                    for kk in 0:(kc - 1)
                        v = _cj(unsafe_load(_padd(a, (pc + kk) * lda + ic + ir + i)))
                        unsafe_store!(dst, aone ? v : alpha * v, kk + 1)
                    end
                end
                for kk in kc:(kcp - 1)
                    unsafe_store!(dst, zero(T), kk + 1)
                end
            end
        end
        ir += MRv
    end
    return nothing
end

@inline function _sym_read(
    ::Type{T}, a::Ptr{T}, lda::Int, i::Int, j::Int, upper::Bool, herm::Bool
) where {T}
    if i == j
        v = unsafe_load(_padd(a, i * lda + j))
        return herm ? _project_real(v) : v
    end
    in_sel = upper ? (i < j) : (i > j)
    if in_sel
        return unsafe_load(_padd(a, i * lda + j))
    else
        v = unsafe_load(_padd(a, j * lda + i))
        return herm ? _cj(v) : v
    end
end

@inline function _pack_a_sym_f32!(
    ap::Ptr{Float32},
    a::Ptr{Float32},
    lda::Int,
    ic::Int,
    mc::Int,
    pc::Int,
    kc::Int,
    kcp::Int,
    upper::Bool,
)
    VW = 8
    ir = 0
    while ir + VW <= mc
        base = ir * kcp
        if !upper
            kfull = min(kc, max(0, (ic + ir + VW - 1) - pc + 1))
            for i in 0:(VW - 1)
                gi = ic + ir + i
                dst = _padd(ap, base + i * kcp)
                ks1 = min(kc, max(0, gi - pc + 1))
                k = 0
                src = _padd(a, gi * lda + pc)
                while k + VW <= ks1
                    _vstore!(Val(VW), _padd(dst, k), _vload(Val(VW), _padd(src, k)))
                    k += VW
                end
                while k < ks1
                    unsafe_store!(dst, unsafe_load(src, k + 1), k + 1)
                    k += 1
                end
                for kk in ks1:(kfull - 1)
                    unsafe_store!(dst, unsafe_load(_padd(a, (pc + kk) * lda + gi)), kk + 1)
                end
            end
            kk = kfull
            while kk + VW <= kc
                _transpose8x8_f32!(
                    _padd(a, (pc + kk) * lda + ic + ir),
                    lda * 4,
                    _padd(ap, base + kk),
                    kcp * 4,
                )
                kk += VW
            end
            for k2 in kk:(kc - 1)
                for i in 0:(VW - 1)
                    v = unsafe_load(_padd(a, (pc + k2) * lda + ic + ir + i))
                    unsafe_store!(_padd(ap, base + i * kcp), v, k2 + 1)
                end
            end
        else
            pe = min(kc, max(0, (ic + ir) - pc))
            kvec_end = pe - (pe % VW)
            for i in 0:(VW - 1)
                gi = ic + ir + i
                dst = _padd(ap, base + i * kcp)
                ks0 = min(kc, max(0, gi - pc))
                for kk in kvec_end:(ks0 - 1)
                    unsafe_store!(dst, unsafe_load(_padd(a, (pc + kk) * lda + gi)), kk + 1)
                end
                k = ks0
                src = _padd(a, gi * lda + pc + ks0)
                while k + VW <= kc
                    _vstore!(Val(VW), _padd(dst, k), _vload(Val(VW), _padd(src, k - ks0)))
                    k += VW
                end
                while k < kc
                    unsafe_store!(dst, unsafe_load(src, k - ks0 + 1), k + 1)
                    k += 1
                end
            end
            kk = 0
            while kk + VW <= kvec_end
                _transpose8x8_f32!(
                    _padd(a, (pc + kk) * lda + ic + ir),
                    lda * 4,
                    _padd(ap, base + kk),
                    kcp * 4,
                )
                kk += VW
            end
        end
        for i in 0:(VW - 1)
            dst = _padd(ap, base + i * kcp)
            for kk in kc:(kcp - 1)
                unsafe_store!(dst, zero(Float32), kk + 1)
            end
        end
        ir += VW
    end
    while ir < mc
        gi = ic + ir
        dst = _padd(ap, ir * kcp)
        if !upper
            ks0 = 0
            ks1 = min(kc, max(0, gi - pc + 1))
            k = 0
            src = _padd(a, gi * lda + pc)
            while k + VW <= ks1
                _vstore!(Val(VW), _padd(dst, k), _vload(Val(VW), _padd(src, k)))
                k += VW
            end
            while k < ks1
                unsafe_store!(dst, unsafe_load(src, k + 1), k + 1)
                k += 1
            end
            for kk in ks1:(kc - 1)
                unsafe_store!(dst, unsafe_load(_padd(a, (pc + kk) * lda + gi)), kk + 1)
            end
        else
            ks0 = min(kc, max(0, gi - pc))
            for kk in 0:(ks0 - 1)
                unsafe_store!(dst, unsafe_load(_padd(a, (pc + kk) * lda + gi)), kk + 1)
            end
            k = ks0
            src = _padd(a, gi * lda + pc + ks0)
            while k + VW <= kc
                _vstore!(Val(VW), _padd(dst, k), _vload(Val(VW), _padd(src, k - ks0)))
                k += VW
            end
            while k < kc
                unsafe_store!(dst, unsafe_load(src, k - ks0 + 1), k + 1)
                k += 1
            end
        end
        for kk in kc:(kcp - 1)
            unsafe_store!(dst, zero(Float32), kk + 1)
        end
        ir += 1
    end
    return nothing
end

@inline function _pack_a_sym!(
    ::Type{T},
    ap::Ptr{T},
    a::Ptr{T},
    lda::Int,
    ic::Int,
    mc::Int,
    pc::Int,
    kc::Int,
    alpha::T,
    kcp::Int,
    upper::Bool,
    herm::Bool,
) where {T}
    MRv = _mr(T)
    VW = _use_simd(T) ? _vw(T) : 1
    aone = alpha == one(T)
    if T === Float32 && aone && _use_simd(T)
        _pack_a_sym_f32!(ap, a, lda, ic, mc, pc, kc, kcp, upper)
        return nothing
    end
    vec_reflect = T === Float64 && aone
    ir = 0
    while ir < mc
        rows = min(MRv, mc - ir)
        base = (div(ir, MRv)) * MRv * kcp
        full = vec_reflect && rows == MRv
        kfull = 0
        if full
            if !upper
                kfull = min(kc, max(0, (ic + ir + MRv - 1) - pc + 1))
                kvec_end = kfull + ((kc - kfull) ÷ 4) * 4
            else
                pe = min(kc, max(0, (ic + ir) - pc))
                kvec_end = pe - (pe % 4)
            end
        else
            kfull = 0
            kvec_end = 0
        end
        for i in 0:(rows - 1)
            gi = ic + ir + i
            dst = _padd(ap, base + i * kcp)
            if !upper
                ks0 = 0
                ks1 = min(kc, max(0, gi - pc + 1))
                kr0 = ks1
                kr1 = full ? kfull : kc
                if kr0 > kr1
                    kr1 = kr0
                end
            else
                ks0 = min(kc, max(0, gi - pc))
                ks1 = kc
                kr0 = full ? kvec_end : 0
                kr1 = ks0
                if kr0 > kr1
                    kr0 = kr1
                end
            end
            k = ks0
            if ks1 > ks0
                src = _padd(a, gi * lda + pc + ks0)
                if _use_simd(T)
                    if aone
                        while k + VW <= ks1
                            _vstore!(
                                Val(VW), _padd(dst, k), _vload(Val(VW), _padd(src, k - ks0))
                            )
                            k += VW
                        end
                    else
                        while k + VW <= ks1
                            _vstore!(
                                Val(VW),
                                _padd(dst, k),
                                _vscale(alpha, _vload(Val(VW), _padd(src, k - ks0))),
                            )
                            k += VW
                        end
                    end
                end
                while k < ks1
                    v = unsafe_load(src, k - ks0 + 1)
                    unsafe_store!(dst, aone ? v : alpha * v, k + 1)
                    k += 1
                end
            end
            for kk in kr0:(kr1 - 1)
                v = unsafe_load(_padd(a, (pc + kk) * lda + gi))
                unsafe_store!(dst, aone ? v : alpha * v, kk + 1)
            end
            for kk in kc:(kcp - 1)
                unsafe_store!(dst, zero(T), kk + 1)
            end
        end
        if full
            if !upper
                kk = kfull
                while kk + 4 <= kc
                    src = _padd(a, (pc + kk) * lda + ic + ir)
                    _transpose4x4_f64!(
                        src, lda * sizeof(T), _padd(ap, base + kk), kcp * sizeof(T)
                    )
                    kk += 4
                end
                for k2 in kk:(kc - 1)
                    for i in 0:(MRv - 1)
                        v = unsafe_load(_padd(a, (pc + k2) * lda + ic + ir + i))
                        unsafe_store!(_padd(ap, base + i * kcp), v, k2 + 1)
                    end
                end
            else
                kk = 0
                while kk + 4 <= kvec_end
                    src = _padd(a, (pc + kk) * lda + ic + ir)
                    _transpose4x4_f64!(
                        src, lda * sizeof(T), _padd(ap, base + kk), kcp * sizeof(T)
                    )
                    kk += 4
                end
            end
        end
        ir += MRv
    end
    return nothing
end

@inline function _pack_b_general!(
    ::Type{T},
    bp::Ptr{T},
    b::Ptr{T},
    ldb::Int,
    pc::Int,
    kc::Int,
    jc::Int,
    nj::Int,
    kcp::Int,
    trans::Bool,
    conjf::Bool,
) where {T}
    NRv = _nr(T)
    VW = _use_simd(T) ? _vw(T) : 1
    if _use_simd(T) && trans
        jr = 0
        while jr < nj
            base = (div(jr, NRv)) * kcp * NRv
            nvalid = min(NRv, nj - jr)
            if nvalid == NRv
                c0 = 0
                while c0 + VW <= NRv
                    kk = 0
                    while kk + VW <= kc
                        src = _padd(b, (jc + jr + c0) * ldb + pc + kk)
                        dst = _padd(bp, base + kk * NRv + c0)
                        if T === Float64
                            _transpose4x4_f64!(src, ldb * 8, dst, NRv * 8)
                        else
                            _transpose8x8_f32!(src, ldb * 4, dst, NRv * 4)
                        end
                        kk += VW
                    end
                    for c in 0:(VW - 1)
                        for k2 in kk:(kc - 1)
                            unsafe_store!(
                                bp,
                                unsafe_load(_padd(b, (jc + jr + c0 + c) * ldb + pc + k2)),
                                base + k2 * NRv + c0 + c + 1,
                            )
                        end
                    end
                    c0 += VW
                end
            else
                for kk in 0:(kc - 1)
                    dst = _padd(bp, base + kk * NRv)
                    for c in 0:(NRv - 1)
                        if jr + c < nj
                            unsafe_store!(
                                dst,
                                unsafe_load(_padd(b, (jc + jr + c) * ldb + pc + kk)),
                                c + 1,
                            )
                        else
                            unsafe_store!(dst, zero(T), c + 1)
                        end
                    end
                end
            end
            for kk in kc:(kcp - 1)
                dst = _padd(bp, base + kk * NRv)
                for c in 0:(NRv - 1)
                    unsafe_store!(dst, zero(T), c + 1)
                end
            end
            jr += NRv
        end
        return nothing
    end
    jr = 0
    while jr < nj
        base = (div(jr, NRv)) * kcp * NRv
        nvalid = min(NRv, nj - jr)
        if _use_simd(T) && !trans && !conjf && nvalid == NRv
            for kk in 0:(kc - 1)
                dst = _padd(bp, base + kk * NRv)
                src = _padd(b, (pc + kk) * ldb + jc + jr)
                q = 0
                while q + VW <= NRv
                    _vstore!(Val(VW), _padd(dst, q), _vload(Val(VW), _padd(src, q)))
                    q += VW
                end
                while q < NRv
                    unsafe_store!(dst, unsafe_load(src, q + 1), q + 1)
                    q += 1
                end
            end
        elseif !trans
            for kk in 0:(kc - 1)
                dst = _padd(bp, base + kk * NRv)
                src = _padd(b, (pc + kk) * ldb + jc + jr)
                for c in 0:(NRv - 1)
                    if jr + c < nj
                        v = unsafe_load(src, c + 1)
                        if conjf
                            v = _cj(v)
                        end
                        unsafe_store!(dst, v, c + 1)
                    else
                        unsafe_store!(dst, zero(T), c + 1)
                    end
                end
            end
        else
            for kk in 0:(kc - 1)
                dst = _padd(bp, base + kk * NRv)
                for c in 0:(NRv - 1)
                    if jr + c < nj
                        v = unsafe_load(_padd(b, (jc + jr + c) * ldb + pc + kk))
                        if conjf
                            v = _cj(v)
                        end
                        unsafe_store!(dst, v, c + 1)
                    else
                        unsafe_store!(dst, zero(T), c + 1)
                    end
                end
            end
        end
        for kk in kc:(kcp - 1)
            dst = _padd(bp, base + kk * NRv)
            for c in 0:(NRv - 1)
                unsafe_store!(dst, zero(T), c + 1)
            end
        end
        jr += NRv
    end
    return nothing
end

# Negate a packed B panel in place. Used when alpha == -1 so the direct-A
# kernel can run its unscaled (alpha == 1) path, which is bitwise identical:
# (-a) * b == a * (-b) and FMA accumulates the same products in the same order.
@inline function _negate_packed_panel!(::Type{T}, p::Ptr{T}, len::Int) where {T}
    VW = _vw(T)
    i = 0
    while i + VW <= len
        _vstore!(Val(VW), _padd(p, i), _vscale(-one(T), _vload(Val(VW), _padd(p, i))))
        i += VW
    end
    while i < len
        unsafe_store!(p, -unsafe_load(p, i + 1), i + 1)
        i += 1
    end
    return nothing
end

@inline function _pack_b_sym!(
    ::Type{T},
    bp::Ptr{T},
    a::Ptr{T},
    lda::Int,
    pc::Int,
    kc::Int,
    jc::Int,
    nj::Int,
    kcp::Int,
    upper::Bool,
    herm::Bool,
) where {T}
    NRv = _nr(T)
    VW = _vw(T)
    jr = 0
    while jr < nj
        base = (jr ÷ NRv) * kcp * NRv
        if jr + NRv <= nj
            for kk in 0:(kc - 1)
                gk = pc + kk
                dst = _padd(bp, base + kk * NRv)
                if !upper
                    ce = min(NRv, max(0, gk - (jc + jr) + 1))
                    c = 0
                    src = _padd(a, gk * lda + jc + jr)
                    while c + VW <= ce
                        _vstore!(Val(VW), _padd(dst, c), _vload(Val(VW), _padd(src, c)))
                        c += VW
                    end
                    while c < ce
                        unsafe_store!(dst, unsafe_load(src, c + 1), c + 1)
                        c += 1
                    end
                    while c < NRv
                        v = unsafe_load(_padd(a, (jc + jr + c) * lda + gk))
                        if herm
                            v = _cj(v)
                        end
                        unsafe_store!(dst, v, c + 1)
                        c += 1
                    end
                else
                    cs = min(NRv, max(0, gk - (jc + jr)))
                    c = 0
                    while c < cs
                        v = unsafe_load(_padd(a, (jc + jr + c) * lda + gk))
                        if herm
                            v = _cj(v)
                        end
                        unsafe_store!(dst, v, c + 1)
                        c += 1
                    end
                    src = _padd(a, gk * lda + jc + jr + cs)
                    while c + VW <= NRv
                        _vstore!(
                            Val(VW), _padd(dst, c), _vload(Val(VW), _padd(src, c - cs))
                        )
                        c += VW
                    end
                    while c < NRv
                        unsafe_store!(dst, unsafe_load(src, c - cs + 1), c + 1)
                        c += 1
                    end
                end
            end
        else
            for kk in 0:(kc - 1)
                dst = _padd(bp, base + kk * NRv)
                for c in 0:(NRv - 1)
                    if jr + c < nj
                        v = _sym_read(T, a, lda, pc + kk, jc + jr + c, upper, herm)
                        unsafe_store!(dst, v, c + 1)
                    else
                        unsafe_store!(dst, zero(T), c + 1)
                    end
                end
            end
        end
        if kc < kcp
            for kk in kc:(kcp - 1)
                dst = _padd(bp, base + kk * NRv)
                for c in 0:(NRv - 1)
                    unsafe_store!(dst, zero(T), c + 1)
                end
            end
        end
        jr += NRv
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Packed microkernels
# ---------------------------------------------------------------------------

@inline function _ukernel_f64_full!(
    ap::Ptr{Float64}, bp::Ptr{Float64}, c::Ptr{Float64}, ldc::Int, kcp::Int
)
    VW = 4
    NR = 12
    z = _vzero(Val(VW), Float64)
    c00 = z
    c01 = z
    c02 = z
    c10 = z
    c11 = z
    c12 = z
    c20 = z
    c21 = z
    c22 = z
    c30 = z
    c31 = z
    c32 = z
    k = 0
    ku = _kunroll(Float64)
    while k + ku <= kcp
        for _ in 0:(ku - 1)
            b0 = _vload(Val(VW), _padd(bp, k * NR))
            b1 = _vload(Val(VW), _padd(bp, k * NR + VW))
            b2 = _vload(Val(VW), _padd(bp, k * NR + 2 * VW))
            a0 = unsafe_load(_padd(ap, 0 * kcp + k))
            a1 = unsafe_load(_padd(ap, 1 * kcp + k))
            a2 = unsafe_load(_padd(ap, 2 * kcp + k))
            a3 = unsafe_load(_padd(ap, 3 * kcp + k))
            c00 = _vmuladd(a0, b0, c00)
            c01 = _vmuladd(a0, b1, c01)
            c02 = _vmuladd(a0, b2, c02)
            c10 = _vmuladd(a1, b0, c10)
            c11 = _vmuladd(a1, b1, c11)
            c12 = _vmuladd(a1, b2, c12)
            c20 = _vmuladd(a2, b0, c20)
            c21 = _vmuladd(a2, b1, c21)
            c22 = _vmuladd(a2, b2, c22)
            c30 = _vmuladd(a3, b0, c30)
            c31 = _vmuladd(a3, b1, c31)
            c32 = _vmuladd(a3, b2, c32)
            k += 1
        end
    end
    while k < kcp
        b0 = _vload(Val(VW), _padd(bp, k * NR))
        b1 = _vload(Val(VW), _padd(bp, k * NR + VW))
        b2 = _vload(Val(VW), _padd(bp, k * NR + 2 * VW))
        a0 = unsafe_load(_padd(ap, 0 * kcp + k))
        a1 = unsafe_load(_padd(ap, 1 * kcp + k))
        a2 = unsafe_load(_padd(ap, 2 * kcp + k))
        a3 = unsafe_load(_padd(ap, 3 * kcp + k))
        c00 = _vmuladd(a0, b0, c00)
        c01 = _vmuladd(a0, b1, c01)
        c02 = _vmuladd(a0, b2, c02)
        c10 = _vmuladd(a1, b0, c10)
        c11 = _vmuladd(a1, b1, c11)
        c12 = _vmuladd(a1, b2, c12)
        c20 = _vmuladd(a2, b0, c20)
        c21 = _vmuladd(a2, b1, c21)
        c22 = _vmuladd(a2, b2, c22)
        c30 = _vmuladd(a3, b0, c30)
        c31 = _vmuladd(a3, b1, c31)
        c32 = _vmuladd(a3, b2, c32)
        k += 1
    end
    for (i, row) in
        enumerate(((c00, c01, c02), (c10, c11, c12), (c20, c21, c22), (c30, c31, c32)))
        base = _padd(c, (i - 1) * ldc)
        _vstore!(Val(VW), _padd(base, 0), _vadd(_vload(Val(VW), _padd(base, 0)), row[1]))
        _vstore!(Val(VW), _padd(base, VW), _vadd(_vload(Val(VW), _padd(base, VW)), row[2]))
        _vstore!(
            Val(VW),
            _padd(base, 2 * VW),
            _vadd(_vload(Val(VW), _padd(base, 2 * VW)), row[3]),
        )
    end
    return nothing
end

@inline function _ukernel_f32_full!(
    ap::Ptr{Float32}, bp::Ptr{Float32}, c::Ptr{Float32}, ldc::Int, kcp::Int
)
    VW = 8
    NR = 16
    z = _vzero(Val(VW), Float32)
    c00 = z
    c01 = z
    c10 = z
    c11 = z
    c20 = z
    c21 = z
    c30 = z
    c31 = z
    c40 = z
    c41 = z
    c50 = z
    c51 = z
    k = 0
    ku = _kunroll(Float32)
    while k + ku <= kcp
        for _ in 0:(ku - 1)
            b0 = _vload(Val(VW), _padd(bp, k * NR))
            b1 = _vload(Val(VW), _padd(bp, k * NR + VW))
            a0 = unsafe_load(_padd(ap, 0 * kcp + k))
            a1 = unsafe_load(_padd(ap, 1 * kcp + k))
            a2 = unsafe_load(_padd(ap, 2 * kcp + k))
            a3 = unsafe_load(_padd(ap, 3 * kcp + k))
            a4 = unsafe_load(_padd(ap, 4 * kcp + k))
            a5 = unsafe_load(_padd(ap, 5 * kcp + k))
            c00 = _vmuladd(a0, b0, c00)
            c01 = _vmuladd(a0, b1, c01)
            c10 = _vmuladd(a1, b0, c10)
            c11 = _vmuladd(a1, b1, c11)
            c20 = _vmuladd(a2, b0, c20)
            c21 = _vmuladd(a2, b1, c21)
            c30 = _vmuladd(a3, b0, c30)
            c31 = _vmuladd(a3, b1, c31)
            c40 = _vmuladd(a4, b0, c40)
            c41 = _vmuladd(a4, b1, c41)
            c50 = _vmuladd(a5, b0, c50)
            c51 = _vmuladd(a5, b1, c51)
            k += 1
        end
    end
    while k < kcp
        b0 = _vload(Val(VW), _padd(bp, k * NR))
        b1 = _vload(Val(VW), _padd(bp, k * NR + VW))
        a0 = unsafe_load(_padd(ap, 0 * kcp + k))
        a1 = unsafe_load(_padd(ap, 1 * kcp + k))
        a2 = unsafe_load(_padd(ap, 2 * kcp + k))
        a3 = unsafe_load(_padd(ap, 3 * kcp + k))
        a4 = unsafe_load(_padd(ap, 4 * kcp + k))
        a5 = unsafe_load(_padd(ap, 5 * kcp + k))
        c00 = _vmuladd(a0, b0, c00)
        c01 = _vmuladd(a0, b1, c01)
        c10 = _vmuladd(a1, b0, c10)
        c11 = _vmuladd(a1, b1, c11)
        c20 = _vmuladd(a2, b0, c20)
        c21 = _vmuladd(a2, b1, c21)
        c30 = _vmuladd(a3, b0, c30)
        c31 = _vmuladd(a3, b1, c31)
        c40 = _vmuladd(a4, b0, c40)
        c41 = _vmuladd(a4, b1, c41)
        c50 = _vmuladd(a5, b0, c50)
        c51 = _vmuladd(a5, b1, c51)
        k += 1
    end
    for (i, row) in
        enumerate(((c00, c01), (c10, c11), (c20, c21), (c30, c31), (c40, c41), (c50, c51)))
        base = _padd(c, (i - 1) * ldc)
        _vstore!(Val(VW), _padd(base, 0), _vadd(_vload(Val(VW), _padd(base, 0)), row[1]))
        _vstore!(Val(VW), _padd(base, VW), _vadd(_vload(Val(VW), _padd(base, VW)), row[2]))
    end
    return nothing
end

@inline function _ukernel_f64_partial!(
    ap::Ptr{Float64},
    bp::Ptr{Float64},
    c::Ptr{Float64},
    ldc::Int,
    kcp::Int,
    rows::Int,
    cols::Int,
    row_base::Int,
    col_base::Int,
    mode::Int,
)
    VW = 4
    NR = 12
    if cols <= 8
        z = _vzero(Val(VW), Float64)
        ku = _kunroll(Float64)
        if cols <= 4
            c0 = z
            c1 = z
            c2 = z
            c3 = z
            k = 0
            while k + ku <= kcp
                for _ in 0:(ku - 1)
                    b0 = _vload(Val(VW), _padd(bp, k * NR))
                    a0 = unsafe_load(_padd(ap, 0 * kcp + k))
                    a1 = unsafe_load(_padd(ap, 1 * kcp + k))
                    a2 = unsafe_load(_padd(ap, 2 * kcp + k))
                    a3 = unsafe_load(_padd(ap, 3 * kcp + k))
                    c0 = _vmuladd(a0, b0, c0)
                    c1 = _vmuladd(a1, b0, c1)
                    c2 = _vmuladd(a2, b0, c2)
                    c3 = _vmuladd(a3, b0, c3)
                    k += 1
                end
            end
            while k < kcp
                b0 = _vload(Val(VW), _padd(bp, k * NR))
                a0 = unsafe_load(_padd(ap, 0 * kcp + k))
                a1 = unsafe_load(_padd(ap, 1 * kcp + k))
                a2 = unsafe_load(_padd(ap, 2 * kcp + k))
                a3 = unsafe_load(_padd(ap, 3 * kcp + k))
                c0 = _vmuladd(a0, b0, c0)
                c1 = _vmuladd(a1, b0, c1)
                c2 = _vmuladd(a2, b0, c2)
                c3 = _vmuladd(a3, b0, c3)
                k += 1
            end
            rows_data = (c0, c1, c2, c3)
            for i in 0:(rows - 1)
                rv = rows_data[i + 1]
                crow = _padd(c, i * ldc)
                if mode == 0 && cols == 4
                    _vstore!(Val(VW), crow, _vadd(_vload(Val(VW), crow), rv))
                else
                    gi = row_base + i
                    for j in 0:(cols - 1)
                        gj = col_base + j
                        keep =
                            mode == 0 || (mode == 1 && gi >= gj) || (mode == 2 && gi <= gj)
                        keep || continue
                        unsafe_store!(crow, unsafe_load(crow, j + 1) + rv[j + 1], j + 1)
                    end
                end
            end
            return nothing
        end
        c00 = z
        c01 = z
        c10 = z
        c11 = z
        c20 = z
        c21 = z
        c30 = z
        c31 = z
        k = 0
        while k + ku <= kcp
            for _ in 0:(ku - 1)
                b0 = _vload(Val(VW), _padd(bp, k * NR))
                b1 = _vload(Val(VW), _padd(bp, k * NR + VW))
                a0 = unsafe_load(_padd(ap, 0 * kcp + k))
                a1 = unsafe_load(_padd(ap, 1 * kcp + k))
                a2 = unsafe_load(_padd(ap, 2 * kcp + k))
                a3 = unsafe_load(_padd(ap, 3 * kcp + k))
                c00 = _vmuladd(a0, b0, c00)
                c01 = _vmuladd(a0, b1, c01)
                c10 = _vmuladd(a1, b0, c10)
                c11 = _vmuladd(a1, b1, c11)
                c20 = _vmuladd(a2, b0, c20)
                c21 = _vmuladd(a2, b1, c21)
                c30 = _vmuladd(a3, b0, c30)
                c31 = _vmuladd(a3, b1, c31)
                k += 1
            end
        end
        while k < kcp
            b0 = _vload(Val(VW), _padd(bp, k * NR))
            b1 = _vload(Val(VW), _padd(bp, k * NR + VW))
            a0 = unsafe_load(_padd(ap, 0 * kcp + k))
            a1 = unsafe_load(_padd(ap, 1 * kcp + k))
            a2 = unsafe_load(_padd(ap, 2 * kcp + k))
            a3 = unsafe_load(_padd(ap, 3 * kcp + k))
            c00 = _vmuladd(a0, b0, c00)
            c01 = _vmuladd(a0, b1, c01)
            c10 = _vmuladd(a1, b0, c10)
            c11 = _vmuladd(a1, b1, c11)
            c20 = _vmuladd(a2, b0, c20)
            c21 = _vmuladd(a2, b1, c21)
            c30 = _vmuladd(a3, b0, c30)
            c31 = _vmuladd(a3, b1, c31)
            k += 1
        end
        rows_data = ((c00, c01), (c10, c11), (c20, c21), (c30, c31))
        for i in 0:(rows - 1)
            rv0, rv1 = rows_data[i + 1]
            crow = _padd(c, i * ldc)
            if mode == 0 && cols == 8
                _vstore!(
                    Val(VW), _padd(crow, 0), _vadd(_vload(Val(VW), _padd(crow, 0)), rv0)
                )
                _vstore!(
                    Val(VW), _padd(crow, VW), _vadd(_vload(Val(VW), _padd(crow, VW)), rv1)
                )
            else
                gi = row_base + i
                for j in 0:(cols - 1)
                    gj = col_base + j
                    keep = mode == 0 || (mode == 1 && gi >= gj) || (mode == 2 && gi <= gj)
                    keep || continue
                    val = j < VW ? rv0[j + 1] : rv1[j - VW + 1]
                    unsafe_store!(crow, unsafe_load(crow, j + 1) + val, j + 1)
                end
            end
        end
        return nothing
    end
    z = _vzero(Val(VW), Float64)
    c00 = z
    c01 = z
    c02 = z
    c10 = z
    c11 = z
    c12 = z
    c20 = z
    c21 = z
    c22 = z
    c30 = z
    c31 = z
    c32 = z
    k = 0
    ku = _kunroll(Float64)
    while k + ku <= kcp
        for _ in 0:(ku - 1)
            b0 = _vload(Val(VW), _padd(bp, k * NR))
            b1 = _vload(Val(VW), _padd(bp, k * NR + VW))
            b2 = _vload(Val(VW), _padd(bp, k * NR + 2 * VW))
            a0 = unsafe_load(_padd(ap, 0 * kcp + k))
            a1 = unsafe_load(_padd(ap, 1 * kcp + k))
            a2 = unsafe_load(_padd(ap, 2 * kcp + k))
            a3 = unsafe_load(_padd(ap, 3 * kcp + k))
            c00 = _vmuladd(a0, b0, c00)
            c01 = _vmuladd(a0, b1, c01)
            c02 = _vmuladd(a0, b2, c02)
            c10 = _vmuladd(a1, b0, c10)
            c11 = _vmuladd(a1, b1, c11)
            c12 = _vmuladd(a1, b2, c12)
            c20 = _vmuladd(a2, b0, c20)
            c21 = _vmuladd(a2, b1, c21)
            c22 = _vmuladd(a2, b2, c22)
            c30 = _vmuladd(a3, b0, c30)
            c31 = _vmuladd(a3, b1, c31)
            c32 = _vmuladd(a3, b2, c32)
            k += 1
        end
    end
    while k < kcp
        b0 = _vload(Val(VW), _padd(bp, k * NR))
        b1 = _vload(Val(VW), _padd(bp, k * NR + VW))
        b2 = _vload(Val(VW), _padd(bp, k * NR + 2 * VW))
        a0 = unsafe_load(_padd(ap, 0 * kcp + k))
        a1 = unsafe_load(_padd(ap, 1 * kcp + k))
        a2 = unsafe_load(_padd(ap, 2 * kcp + k))
        a3 = unsafe_load(_padd(ap, 3 * kcp + k))
        c00 = _vmuladd(a0, b0, c00)
        c01 = _vmuladd(a0, b1, c01)
        c02 = _vmuladd(a0, b2, c02)
        c10 = _vmuladd(a1, b0, c10)
        c11 = _vmuladd(a1, b1, c11)
        c12 = _vmuladd(a1, b2, c12)
        c20 = _vmuladd(a2, b0, c20)
        c21 = _vmuladd(a2, b1, c21)
        c22 = _vmuladd(a2, b2, c22)
        c30 = _vmuladd(a3, b0, c30)
        c31 = _vmuladd(a3, b1, c31)
        c32 = _vmuladd(a3, b2, c32)
        k += 1
    end
    if rows >= 4
        rows_data = ((c00, c01, c02), (c10, c11, c12), (c20, c21, c22), (c30, c31, c32))
    else
        rows_data = ((c00, c01, c02), (c10, c11, c12), (c20, c21, c22), (c30, c31, c32))
    end
    for i in 0:(rows - 1)
        row = rows_data[i + 1]
        gi = row_base + i
        crow = _padd(c, i * ldc)
        for q in 0:(3 - 1)
            vec = row[q + 1]
            jbase = q * 4
            for lane in 0:(4 - 1)
                j = jbase + lane
                j < cols || continue
                gj = col_base + j
                keep = mode == 0 || (mode == 1 && gi >= gj) || (mode == 2 && gi <= gj)
                keep || continue
                unsafe_store!(crow, unsafe_load(crow, j + 1) + vec[lane + 1], j + 1)
            end
        end
    end
    return nothing
end

@inline function _ukernel_f32_partial!(
    ap::Ptr{Float32},
    bp::Ptr{Float32},
    c::Ptr{Float32},
    ldc::Int,
    kcp::Int,
    rows::Int,
    cols::Int,
    row_base::Int,
    col_base::Int,
    mode::Int,
)
    VW = 8
    NR = 16
    if cols <= 8
        z = _vzero(Val(VW), Float32)
        c0 = z
        c1 = z
        c2 = z
        c3 = z
        c4 = z
        c5 = z
        ku = _kunroll(Float32)
        k = 0
        while k + ku <= kcp
            for _ in 0:(ku - 1)
                b0 = _vload(Val(VW), _padd(bp, k * NR))
                a0 = unsafe_load(_padd(ap, 0 * kcp + k))
                a1 = unsafe_load(_padd(ap, 1 * kcp + k))
                a2 = unsafe_load(_padd(ap, 2 * kcp + k))
                a3 = unsafe_load(_padd(ap, 3 * kcp + k))
                a4 = unsafe_load(_padd(ap, 4 * kcp + k))
                a5 = unsafe_load(_padd(ap, 5 * kcp + k))
                c0 = _vmuladd(a0, b0, c0)
                c1 = _vmuladd(a1, b0, c1)
                c2 = _vmuladd(a2, b0, c2)
                c3 = _vmuladd(a3, b0, c3)
                c4 = _vmuladd(a4, b0, c4)
                c5 = _vmuladd(a5, b0, c5)
                k += 1
            end
        end
        while k < kcp
            b0 = _vload(Val(VW), _padd(bp, k * NR))
            a0 = unsafe_load(_padd(ap, 0 * kcp + k))
            a1 = unsafe_load(_padd(ap, 1 * kcp + k))
            a2 = unsafe_load(_padd(ap, 2 * kcp + k))
            a3 = unsafe_load(_padd(ap, 3 * kcp + k))
            a4 = unsafe_load(_padd(ap, 4 * kcp + k))
            a5 = unsafe_load(_padd(ap, 5 * kcp + k))
            c0 = _vmuladd(a0, b0, c0)
            c1 = _vmuladd(a1, b0, c1)
            c2 = _vmuladd(a2, b0, c2)
            c3 = _vmuladd(a3, b0, c3)
            c4 = _vmuladd(a4, b0, c4)
            c5 = _vmuladd(a5, b0, c5)
            k += 1
        end
        rows_data = (c0, c1, c2, c3, c4, c5)
        for i in 0:(rows - 1)
            rv = rows_data[i + 1]
            crow = _padd(c, i * ldc)
            if mode == 0 && cols == 8
                _vstore!(Val(VW), crow, _vadd(_vload(Val(VW), crow), rv))
            else
                gi = row_base + i
                for j in 0:(cols - 1)
                    gj = col_base + j
                    keep = mode == 0 || (mode == 1 && gi >= gj) || (mode == 2 && gi <= gj)
                    keep || continue
                    unsafe_store!(crow, unsafe_load(crow, j + 1) + rv[j + 1], j + 1)
                end
            end
        end
        return nothing
    end
    z = _vzero(Val(VW), Float32)
    c00 = z
    c01 = z
    c10 = z
    c11 = z
    c20 = z
    c21 = z
    c30 = z
    c31 = z
    c40 = z
    c41 = z
    c50 = z
    c51 = z
    k = 0
    ku = _kunroll(Float32)
    while k + ku <= kcp
        for _ in 0:(ku - 1)
            b0 = _vload(Val(VW), _padd(bp, k * NR))
            b1 = _vload(Val(VW), _padd(bp, k * NR + VW))
            a0 = unsafe_load(_padd(ap, 0 * kcp + k))
            a1 = unsafe_load(_padd(ap, 1 * kcp + k))
            a2 = unsafe_load(_padd(ap, 2 * kcp + k))
            a3 = unsafe_load(_padd(ap, 3 * kcp + k))
            a4 = unsafe_load(_padd(ap, 4 * kcp + k))
            a5 = unsafe_load(_padd(ap, 5 * kcp + k))
            c00 = _vmuladd(a0, b0, c00)
            c01 = _vmuladd(a0, b1, c01)
            c10 = _vmuladd(a1, b0, c10)
            c11 = _vmuladd(a1, b1, c11)
            c20 = _vmuladd(a2, b0, c20)
            c21 = _vmuladd(a2, b1, c21)
            c30 = _vmuladd(a3, b0, c30)
            c31 = _vmuladd(a3, b1, c31)
            c40 = _vmuladd(a4, b0, c40)
            c41 = _vmuladd(a4, b1, c41)
            c50 = _vmuladd(a5, b0, c50)
            c51 = _vmuladd(a5, b1, c51)
            k += 1
        end
    end
    while k < kcp
        b0 = _vload(Val(VW), _padd(bp, k * NR))
        b1 = _vload(Val(VW), _padd(bp, k * NR + VW))
        a0 = unsafe_load(_padd(ap, 0 * kcp + k))
        a1 = unsafe_load(_padd(ap, 1 * kcp + k))
        a2 = unsafe_load(_padd(ap, 2 * kcp + k))
        a3 = unsafe_load(_padd(ap, 3 * kcp + k))
        a4 = unsafe_load(_padd(ap, 4 * kcp + k))
        a5 = unsafe_load(_padd(ap, 5 * kcp + k))
        c00 = _vmuladd(a0, b0, c00)
        c01 = _vmuladd(a0, b1, c01)
        c10 = _vmuladd(a1, b0, c10)
        c11 = _vmuladd(a1, b1, c11)
        c20 = _vmuladd(a2, b0, c20)
        c21 = _vmuladd(a2, b1, c21)
        c30 = _vmuladd(a3, b0, c30)
        c31 = _vmuladd(a3, b1, c31)
        c40 = _vmuladd(a4, b0, c40)
        c41 = _vmuladd(a4, b1, c41)
        c50 = _vmuladd(a5, b0, c50)
        c51 = _vmuladd(a5, b1, c51)
        k += 1
    end
    if rows >= 6
        rows_data = ((c00, c01), (c10, c11), (c20, c21), (c30, c31), (c40, c41), (c50, c51))
    else
        rows_data = ((c00, c01), (c10, c11), (c20, c21), (c30, c31), (c40, c41), (c50, c51))
    end
    for i in 0:(rows - 1)
        row = rows_data[i + 1]
        gi = row_base + i
        crow = _padd(c, i * ldc)
        for q in 0:(2 - 1)
            vec = row[q + 1]
            jbase = q * 8
            for lane in 0:(8 - 1)
                j = jbase + lane
                j < cols || continue
                gj = col_base + j
                keep = mode == 0 || (mode == 1 && gi >= gj) || (mode == 2 && gi <= gj)
                keep || continue
                unsafe_store!(crow, unsafe_load(crow, j + 1) + vec[lane + 1], j + 1)
            end
        end
    end
    return nothing
end

@inline function _ukernel_partial_simd!(
    ::Type{T},
    ap::Ptr{T},
    bp::Ptr{T},
    c::Ptr{T},
    ldc::Int,
    kcp::Int,
    rows::Int,
    cols::Int,
    row_base::Int,
    col_base::Int,
    mode::Int,
) where {T}
    if T === Float64
        _ukernel_f64_partial!(ap, bp, c, ldc, kcp, rows, cols, row_base, col_base, mode)
    elseif T === Float32
        _ukernel_f32_partial!(ap, bp, c, ldc, kcp, rows, cols, row_base, col_base, mode)
    else
        _ukernel_packed_generic!(
            T, ap, bp, c, ldc, kcp, rows, cols, row_base, col_base, mode
        )
    end
    return nothing
end

@inline function _ukernel_full!(
    ::Type{T}, ap::Ptr{T}, bp::Ptr{T}, c::Ptr{T}, ldc::Int, kcp::Int
) where {T}
    if T === Float64
        _ukernel_f64_full!(ap, bp, c, ldc, kcp)
    elseif T === Float32
        _ukernel_f32_full!(ap, bp, c, ldc, kcp)
    else
        error("unreachable")
    end
    return nothing
end

# Generic packed tile used for complex scalars, edge tiles and masked triangle
# tiles.  `mode`: 0 = full, 1 = lower, 2 = upper.
@inline function _ukernel_packed_generic!(
    ::Type{T},
    ap::Ptr{T},
    bp::Ptr{T},
    c::Ptr{T},
    ldc::Int,
    kcp::Int,
    rows::Int,
    cols::Int,
    row_base::Int,
    col_base::Int,
    mode::Int,
) where {T}
    NRv = _nr(T)
    @inbounds for i in 0:(rows - 1)
        gi = row_base + i
        arow = _padd(ap, i * kcp)
        crow = _padd(c, i * ldc)
        for j in 0:(cols - 1)
            gj = col_base + j
            if (mode == 1 && gi < gj) || (mode == 2 && gi > gj)
                continue
            end
            s = zero(T)
            for k in 0:(kcp - 1)
                av = unsafe_load(_padd(arow, k))
                bv = unsafe_load(_padd(bp, k * NRv + j))
                s = _fmac(av, bv, s)
            end
            unsafe_store!(crow, unsafe_load(crow, j + 1) + s, j + 1)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Packed GEMM core (also drives SYRK/SYR2K/HERK/HER2K/SYMM/HEMM)
# ---------------------------------------------------------------------------

struct _GemmCtx{T}
    c::Ptr{T}
    ldc::Int
    a::Ptr{T}
    lda::Int
    atr::Bool
    acj::Bool
    asym::Bool
    aherm::Bool
    b::Ptr{T}
    ldb::Int
    btr::Bool
    bcj::Bool
    bsym::Bool
    bherm::Bool
    m::Int
    n::Int
    k::Int
    alpha::T
    mode::Int
    upper::Bool
    ap::Ptr{T}
    bp::Ptr{T}
end

@inline _as_realptr(::Type{R}, p::Ptr{S}) where {R,S} = reinterpret(Ptr{R}, p)

@generated function _store_cplx_row!(
    ::Type{T}, crow::Ptr{T}, re::NTuple{N,R}, im::NTuple{N,R}, col_off::Int
) where {R,T<:Complex{R},N}
    ex = Expr[]
    for lane in 1:N
        push!(ex, quote
            p = _padd(crow, col_off + $(lane - 1))
            old = unsafe_load(p)
            unsafe_store!(p, $T(real(old) + re[$lane], imag(old) + im[$lane]))
        end)
    end
    return Expr(:block, Expr(:meta, :inline), ex..., :(return nothing))
end

# ---------------------------------------------------------------------------
# Complex SIMD primitives (LLVM vector FMAs and interleaved splits)
# ---------------------------------------------------------------------------

@inline function _v4load(p::Ptr{Float64})
    Base.llvmcall(
        (
            """
    define [4 x double] @entry(ptr %p) alwaysinline {
    top:
        %v = load <4 x double>, ptr %p, align 1
        %a = alloca [4 x double], align 32
        store <4 x double> %v, ptr %a, align 32
        %out = load [4 x double], ptr %a, align 32
        ret [4 x double] %out
    }
""",
            "entry",
        ),
        NTuple{4,Float64},
        Tuple{Ptr{Float64}},
        p,
    )
end

@inline function _v4store!(p::Ptr{Float64}, v::NTuple{4,Float64})
    Base.llvmcall(
        (
            """
    define void @entry(ptr %p, [4 x double] %v) alwaysinline {
    top:
        %a = alloca [4 x double], align 32
        store [4 x double] %v, ptr %a, align 32
        %vv = load <4 x double>, ptr %a, align 32
        store <4 x double> %vv, ptr %p, align 1
        ret void
    }
""",
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{Float64},NTuple{4,Float64}},
        p,
        v,
    )
end

@inline function _v4fmadd(a::NTuple{4,Float64}, b::NTuple{4,Float64}, c::NTuple{4,Float64})
    Base.llvmcall(
        (
            """
    define [4 x double] @entry([4 x double] %a, [4 x double] %b, [4 x double] %c) alwaysinline {
    top:
        %at = alloca [4 x double], align 32
        store [4 x double] %a, ptr %at, align 32
        %av = load <4 x double>, ptr %at, align 32
        %bt = alloca [4 x double], align 32
        store [4 x double] %b, ptr %bt, align 32
        %bv = load <4 x double>, ptr %bt, align 32
        %ct = alloca [4 x double], align 32
        store [4 x double] %c, ptr %ct, align 32
        %cv = load <4 x double>, ptr %ct, align 32
        %r = call <4 x double> @llvm.fmuladd.v4f64(<4 x double> %av, <4 x double> %bv, <4 x double> %cv)
        store <4 x double> %r, ptr %at, align 32
        %out = load [4 x double], ptr %at, align 32
        ret [4 x double] %out
    }
""",
            "entry",
        ),
        NTuple{4,Float64},
        Tuple{NTuple{4,Float64},NTuple{4,Float64},NTuple{4,Float64}},
        a,
        b,
        c,
    )
end

@inline function _v4splat(x::Float64)
    Base.llvmcall(
        (
            """
    define [4 x double] @entry(double %x) alwaysinline {
    top:
        %v0 = insertelement <4 x double> poison, double %x, i32 0
        %r = shufflevector <4 x double> %v0, <4 x double> poison, <4 x i32> zeroinitializer
        %a = alloca [4 x double], align 32
        store <4 x double> %r, ptr %a, align 32
        %out = load [4 x double], ptr %a, align 32
        ret [4 x double] %out
    }
""",
            "entry",
        ),
        NTuple{4,Float64},
        Tuple{Float64},
        x,
    )
end

@inline function _v8load(p::Ptr{Float32})
    Base.llvmcall(
        (
            """
    define [8 x float] @entry(ptr %p) alwaysinline {
    top:
        %v = load <8 x float>, ptr %p, align 1
        %a = alloca [8 x float], align 32
        store <8 x float> %v, ptr %a, align 32
        %out = load [8 x float], ptr %a, align 32
        ret [8 x float] %out
    }
""",
            "entry",
        ),
        NTuple{8,Float32},
        Tuple{Ptr{Float32}},
        p,
    )
end

@inline function _v8store!(p::Ptr{Float32}, v::NTuple{8,Float32})
    Base.llvmcall(
        (
            """
    define void @entry(ptr %p, [8 x float] %v) alwaysinline {
    top:
        %a = alloca [8 x float], align 32
        store [8 x float] %v, ptr %a, align 32
        %vv = load <8 x float>, ptr %a, align 32
        store <8 x float> %vv, ptr %p, align 1
        ret void
    }
""",
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{Float32},NTuple{8,Float32}},
        p,
        v,
    )
end

@inline function _v8fmadd(a::NTuple{8,Float32}, b::NTuple{8,Float32}, c::NTuple{8,Float32})
    Base.llvmcall(
        (
            """
    define [8 x float] @entry([8 x float] %a, [8 x float] %b, [8 x float] %c) alwaysinline {
    top:
        %at = alloca [8 x float], align 32
        store [8 x float] %a, ptr %at, align 32
        %av = load <8 x float>, ptr %at, align 32
        %bt = alloca [8 x float], align 32
        store [8 x float] %b, ptr %bt, align 32
        %bv = load <8 x float>, ptr %bt, align 32
        %ct = alloca [8 x float], align 32
        store [8 x float] %c, ptr %ct, align 32
        %cv = load <8 x float>, ptr %ct, align 32
        %r = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %av, <8 x float> %bv, <8 x float> %cv)
        store <8 x float> %r, ptr %at, align 32
        %out = load [8 x float], ptr %at, align 32
        ret [8 x float] %out
    }
""",
            "entry",
        ),
        NTuple{8,Float32},
        Tuple{NTuple{8,Float32},NTuple{8,Float32},NTuple{8,Float32}},
        a,
        b,
        c,
    )
end

@inline function _v8splat(x::Float32)
    Base.llvmcall(
        (
            """
    define [8 x float] @entry(float %x) alwaysinline {
    top:
        %v0 = insertelement <8 x float> poison, float %x, i32 0
        %r = shufflevector <8 x float> %v0, <8 x float> poison, <8 x i32> zeroinitializer
        %a = alloca [8 x float], align 32
        store <8 x float> %r, ptr %a, align 32
        %out = load [8 x float], ptr %a, align 32
        ret [8 x float] %out
    }
""",
            "entry",
        ),
        NTuple{8,Float32},
        Tuple{Float32},
        x,
    )
end

@inline function _v4mul(v::NTuple{4,Float64}, w::NTuple{4,Float64})
    Base.llvmcall(
        (
            """
    define [4 x double] @entry([4 x double] %a, [4 x double] %b) alwaysinline {
    top:
        %at = alloca [4 x double], align 32
        store [4 x double] %a, ptr %at, align 32
        %av = load <4 x double>, ptr %at, align 32
        %bt = alloca [4 x double], align 32
        store [4 x double] %b, ptr %bt, align 32
        %bv = load <4 x double>, ptr %bt, align 32
        %r = fmul <4 x double> %av, %bv
        store <4 x double> %r, ptr %at, align 32
        %out = load [4 x double], ptr %at, align 32
        ret [4 x double] %out
    }
""",
            "entry",
        ),
        NTuple{4,Float64},
        Tuple{NTuple{4,Float64},NTuple{4,Float64}},
        v,
        w,
    )
end

@inline function _v4sub(v::NTuple{4,Float64}, w::NTuple{4,Float64})
    Base.llvmcall(
        (
            """
    define [4 x double] @entry([4 x double] %a, [4 x double] %b) alwaysinline {
    top:
        %at = alloca [4 x double], align 32
        store [4 x double] %a, ptr %at, align 32
        %av = load <4 x double>, ptr %at, align 32
        %bt = alloca [4 x double], align 32
        store [4 x double] %b, ptr %bt, align 32
        %bv = load <4 x double>, ptr %bt, align 32
        %r = fsub <4 x double> %av, %bv
        store <4 x double> %r, ptr %at, align 32
        %out = load [4 x double], ptr %at, align 32
        ret [4 x double] %out
    }
""",
            "entry",
        ),
        NTuple{4,Float64},
        Tuple{NTuple{4,Float64},NTuple{4,Float64}},
        v,
        w,
    )
end

@inline function _v4div(v::NTuple{4,Float64}, x::Float64)
    Base.llvmcall(
        (
            """
    define [4 x double] @entry([4 x double] %a, double %s) alwaysinline {
    top:
        %at = alloca [4 x double], align 32
        store [4 x double] %a, ptr %at, align 32
        %av = load <4 x double>, ptr %at, align 32
        %v0 = insertelement <4 x double> poison, double %s, i32 0
        %sv = shufflevector <4 x double> %v0, <4 x double> poison, <4 x i32> zeroinitializer
        %r = fdiv <4 x double> %av, %sv
        store <4 x double> %r, ptr %at, align 32
        %out = load [4 x double], ptr %at, align 32
        ret [4 x double] %out
    }
""",
            "entry",
        ),
        NTuple{4,Float64},
        Tuple{NTuple{4,Float64},Float64},
        v,
        x,
    )
end

@inline function _v8mul(v::NTuple{8,Float32}, w::NTuple{8,Float32})
    Base.llvmcall(
        (
            """
    define [8 x float] @entry([8 x float] %a, [8 x float] %b) alwaysinline {
    top:
        %at = alloca [8 x float], align 32
        store [8 x float] %a, ptr %at, align 32
        %av = load <8 x float>, ptr %at, align 32
        %bt = alloca [8 x float], align 32
        store [8 x float] %b, ptr %bt, align 32
        %bv = load <8 x float>, ptr %bt, align 32
        %r = fmul <8 x float> %av, %bv
        store <8 x float> %r, ptr %at, align 32
        %out = load [8 x float], ptr %at, align 32
        ret [8 x float] %out
    }
""",
            "entry",
        ),
        NTuple{8,Float32},
        Tuple{NTuple{8,Float32},NTuple{8,Float32}},
        v,
        w,
    )
end

@inline function _v8sub(v::NTuple{8,Float32}, w::NTuple{8,Float32})
    Base.llvmcall(
        (
            """
    define [8 x float] @entry([8 x float] %a, [8 x float] %b) alwaysinline {
    top:
        %at = alloca [8 x float], align 32
        store [8 x float] %a, ptr %at, align 32
        %av = load <8 x float>, ptr %at, align 32
        %bt = alloca [8 x float], align 32
        store [8 x float] %b, ptr %bt, align 32
        %bv = load <8 x float>, ptr %bt, align 32
        %r = fsub <8 x float> %av, %bv
        store <8 x float> %r, ptr %at, align 32
        %out = load [8 x float], ptr %at, align 32
        ret [8 x float] %out
    }
""",
            "entry",
        ),
        NTuple{8,Float32},
        Tuple{NTuple{8,Float32},NTuple{8,Float32}},
        v,
        w,
    )
end

@inline function _v8div(v::NTuple{8,Float32}, x::Float32)
    Base.llvmcall(
        (
            """
    define [8 x float] @entry([8 x float] %a, float %s) alwaysinline {
    top:
        %at = alloca [8 x float], align 32
        store [8 x float] %a, ptr %at, align 32
        %av = load <8 x float>, ptr %at, align 32
        %v0 = insertelement <8 x float> poison, float %s, i32 0
        %sv = shufflevector <8 x float> %v0, <8 x float> poison, <8 x i32> zeroinitializer
        %r = fdiv <8 x float> %av, %sv
        store <8 x float> %r, ptr %at, align 32
        %out = load [8 x float], ptr %at, align 32
        ret [8 x float] %out
    }
""",
            "entry",
        ),
        NTuple{8,Float32},
        Tuple{NTuple{8,Float32},Float32},
        v,
        x,
    )
end

@inline function _v4add(v::NTuple{4,Float64}, w::NTuple{4,Float64})
    Base.llvmcall(
        (
            """
    define [4 x double] @entry([4 x double] %a, [4 x double] %b) alwaysinline {
    top:
        %at = alloca [4 x double], align 32
        store [4 x double] %a, ptr %at, align 32
        %av = load <4 x double>, ptr %at, align 32
        %bt = alloca [4 x double], align 32
        store [4 x double] %b, ptr %bt, align 32
        %bv = load <4 x double>, ptr %bt, align 32
        %r = fadd <4 x double> %av, %bv
        store <4 x double> %r, ptr %at, align 32
        %out = load [4 x double], ptr %at, align 32
        ret [4 x double] %out
    }
""",
            "entry",
        ),
        NTuple{4,Float64},
        Tuple{NTuple{4,Float64},NTuple{4,Float64}},
        v,
        w,
    )
end

@inline function _v8add(v::NTuple{8,Float32}, w::NTuple{8,Float32})
    Base.llvmcall(
        (
            """
    define [8 x float] @entry([8 x float] %a, [8 x float] %b) alwaysinline {
    top:
        %at = alloca [8 x float], align 32
        store [8 x float] %a, ptr %at, align 32
        %av = load <8 x float>, ptr %at, align 32
        %bt = alloca [8 x float], align 32
        store [8 x float] %b, ptr %bt, align 32
        %bv = load <8 x float>, ptr %bt, align 32
        %r = fadd <8 x float> %av, %bv
        store <8 x float> %r, ptr %at, align 32
        %out = load [8 x float], ptr %at, align 32
        ret [8 x float] %out
    }
""",
            "entry",
        ),
        NTuple{8,Float32},
        Tuple{NTuple{8,Float32},NTuple{8,Float32}},
        v,
        w,
    )
end

@inline function _transpose8x8_f32!(
    src::Ptr{Float32}, lds::Int, dst::Ptr{Float32}, ldd::Int
)
    Base.llvmcall(
        (
            """
define void @entry(ptr %src, i64 %lds, ptr %dst, i64 %ldd) alwaysinline {
top:
  %sp1 = getelementptr i8, ptr %src, i64 %lds
  %sp2 = getelementptr i8, ptr %sp1, i64 %lds
  %sp3 = getelementptr i8, ptr %sp2, i64 %lds
  %sp4 = getelementptr i8, ptr %sp3, i64 %lds
  %sp5 = getelementptr i8, ptr %sp4, i64 %lds
  %sp6 = getelementptr i8, ptr %sp5, i64 %lds
  %sp7 = getelementptr i8, ptr %sp6, i64 %lds
  %v0 = load <8 x float>, ptr %src, align 1
  %v1 = load <8 x float>, ptr %sp1, align 1
  %v2 = load <8 x float>, ptr %sp2, align 1
  %v3 = load <8 x float>, ptr %sp3, align 1
  %v4 = load <8 x float>, ptr %sp4, align 1
  %v5 = load <8 x float>, ptr %sp5, align 1
  %v6 = load <8 x float>, ptr %sp6, align 1
  %v7 = load <8 x float>, ptr %sp7, align 1
  %t0 = shufflevector <8 x float> %v0, <8 x float> %v1, <8 x i32> <i32 0, i32 8, i32 1, i32 9, i32 4, i32 12, i32 5, i32 13>
  %t1 = shufflevector <8 x float> %v0, <8 x float> %v1, <8 x i32> <i32 2, i32 10, i32 3, i32 11, i32 6, i32 14, i32 7, i32 15>
  %t2 = shufflevector <8 x float> %v2, <8 x float> %v3, <8 x i32> <i32 0, i32 8, i32 1, i32 9, i32 4, i32 12, i32 5, i32 13>
  %t3 = shufflevector <8 x float> %v2, <8 x float> %v3, <8 x i32> <i32 2, i32 10, i32 3, i32 11, i32 6, i32 14, i32 7, i32 15>
  %t4 = shufflevector <8 x float> %v4, <8 x float> %v5, <8 x i32> <i32 0, i32 8, i32 1, i32 9, i32 4, i32 12, i32 5, i32 13>
  %t5 = shufflevector <8 x float> %v4, <8 x float> %v5, <8 x i32> <i32 2, i32 10, i32 3, i32 11, i32 6, i32 14, i32 7, i32 15>
  %t6 = shufflevector <8 x float> %v6, <8 x float> %v7, <8 x i32> <i32 0, i32 8, i32 1, i32 9, i32 4, i32 12, i32 5, i32 13>
  %t7 = shufflevector <8 x float> %v6, <8 x float> %v7, <8 x i32> <i32 2, i32 10, i32 3, i32 11, i32 6, i32 14, i32 7, i32 15>
  %s0 = shufflevector <8 x float> %t0, <8 x float> %t2, <8 x i32> <i32 0, i32 1, i32 8, i32 9, i32 4, i32 5, i32 12, i32 13>
  %s1 = shufflevector <8 x float> %t0, <8 x float> %t2, <8 x i32> <i32 2, i32 3, i32 10, i32 11, i32 6, i32 7, i32 14, i32 15>
  %s2 = shufflevector <8 x float> %t1, <8 x float> %t3, <8 x i32> <i32 0, i32 1, i32 8, i32 9, i32 4, i32 5, i32 12, i32 13>
  %s3 = shufflevector <8 x float> %t1, <8 x float> %t3, <8 x i32> <i32 2, i32 3, i32 10, i32 11, i32 6, i32 7, i32 14, i32 15>
  %s4 = shufflevector <8 x float> %t4, <8 x float> %t6, <8 x i32> <i32 0, i32 1, i32 8, i32 9, i32 4, i32 5, i32 12, i32 13>
  %s5 = shufflevector <8 x float> %t4, <8 x float> %t6, <8 x i32> <i32 2, i32 3, i32 10, i32 11, i32 6, i32 7, i32 14, i32 15>
  %s6 = shufflevector <8 x float> %t5, <8 x float> %t7, <8 x i32> <i32 0, i32 1, i32 8, i32 9, i32 4, i32 5, i32 12, i32 13>
  %s7 = shufflevector <8 x float> %t5, <8 x float> %t7, <8 x i32> <i32 2, i32 3, i32 10, i32 11, i32 6, i32 7, i32 14, i32 15>
  %o0 = shufflevector <8 x float> %s0, <8 x float> %s4, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 8, i32 9, i32 10, i32 11>
  %o1 = shufflevector <8 x float> %s1, <8 x float> %s5, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 8, i32 9, i32 10, i32 11>
  %o2 = shufflevector <8 x float> %s2, <8 x float> %s6, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 8, i32 9, i32 10, i32 11>
  %o3 = shufflevector <8 x float> %s3, <8 x float> %s7, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 8, i32 9, i32 10, i32 11>
  %o4 = shufflevector <8 x float> %s0, <8 x float> %s4, <8 x i32> <i32 4, i32 5, i32 6, i32 7, i32 12, i32 13, i32 14, i32 15>
  %o5 = shufflevector <8 x float> %s1, <8 x float> %s5, <8 x i32> <i32 4, i32 5, i32 6, i32 7, i32 12, i32 13, i32 14, i32 15>
  %o6 = shufflevector <8 x float> %s2, <8 x float> %s6, <8 x i32> <i32 4, i32 5, i32 6, i32 7, i32 12, i32 13, i32 14, i32 15>
  %o7 = shufflevector <8 x float> %s3, <8 x float> %s7, <8 x i32> <i32 4, i32 5, i32 6, i32 7, i32 12, i32 13, i32 14, i32 15>
  store <8 x float> %o0, ptr %dst, align 1
  %dp1 = getelementptr i8, ptr %dst, i64 %ldd
  store <8 x float> %o1, ptr %dp1, align 1
  %dp2 = getelementptr i8, ptr %dp1, i64 %ldd
  store <8 x float> %o2, ptr %dp2, align 1
  %dp3 = getelementptr i8, ptr %dp2, i64 %ldd
  store <8 x float> %o3, ptr %dp3, align 1
  %dp4 = getelementptr i8, ptr %dp3, i64 %ldd
  store <8 x float> %o4, ptr %dp4, align 1
  %dp5 = getelementptr i8, ptr %dp4, i64 %ldd
  store <8 x float> %o5, ptr %dp5, align 1
  %dp6 = getelementptr i8, ptr %dp5, i64 %ldd
  store <8 x float> %o6, ptr %dp6, align 1
  %dp7 = getelementptr i8, ptr %dp6, i64 %ldd
  store <8 x float> %o7, ptr %dp7, align 1
  ret void
}
    """,
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{Float32},Int,Ptr{Float32},Int},
        src,
        lds,
        dst,
        ldd,
    )
end

@inline function _transpose4x4_f64!(
    src::Ptr{Float64}, lds::Int, dst::Ptr{Float64}, ldd::Int
)
    Base.llvmcall(
        (
            """
define void @entry(ptr %src, i64 %lds, ptr %dst, i64 %ldd) alwaysinline {
top:
  %sp1 = getelementptr i8, ptr %src, i64 %lds
  %sp2 = getelementptr i8, ptr %sp1, i64 %lds
  %sp3 = getelementptr i8, ptr %sp2, i64 %lds
  %v0 = load <4 x double>, ptr %src, align 1
  %v1 = load <4 x double>, ptr %sp1, align 1
  %v2 = load <4 x double>, ptr %sp2, align 1
  %v3 = load <4 x double>, ptr %sp3, align 1
  %t0 = shufflevector <4 x double> %v0, <4 x double> %v1, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %t1 = shufflevector <4 x double> %v0, <4 x double> %v1, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %t2 = shufflevector <4 x double> %v2, <4 x double> %v3, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %t3 = shufflevector <4 x double> %v2, <4 x double> %v3, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %o0 = shufflevector <4 x double> %t0, <4 x double> %t2, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %o2 = shufflevector <4 x double> %t0, <4 x double> %t2, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %o1 = shufflevector <4 x double> %t1, <4 x double> %t3, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %o3 = shufflevector <4 x double> %t1, <4 x double> %t3, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %dp1 = getelementptr i8, ptr %dst, i64 %ldd
  %dp2 = getelementptr i8, ptr %dp1, i64 %ldd
  %dp3 = getelementptr i8, ptr %dp2, i64 %ldd
  store <4 x double> %o0, ptr %dst, align 1
  store <4 x double> %o1, ptr %dp1, align 1
  store <4 x double> %o2, ptr %dp2, align 1
  store <4 x double> %o3, ptr %dp3, align 1
  ret void
}
    """,
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{Float64},Int,Ptr{Float64},Int},
        src,
        lds,
        dst,
        ldd,
    )
end

@inline function _cplx_transA4_f64!(
    src::Ptr{ComplexF64}, lds::Int, dst::Ptr{Float64}, ldd::Int, sign::Float64
)
    Base.llvmcall(
        (
            """
define void @entry(ptr %src, i64 %lds, ptr %dst, i64 %ldd, double %sign) alwaysinline {
top:
  %v0 = load <4 x double>, ptr %src, align 1
  %sp1 = getelementptr i8, ptr %src, i64 %lds
  %v1 = load <4 x double>, ptr %sp1, align 1
  %sp2 = getelementptr i8, ptr %sp1, i64 %lds
  %v2 = load <4 x double>, ptr %sp2, align 1
  %sp3 = getelementptr i8, ptr %sp2, i64 %lds
  %v3 = load <4 x double>, ptr %sp3, align 1
  %t0 = shufflevector <4 x double> %v0, <4 x double> %v1, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %t1 = shufflevector <4 x double> %v0, <4 x double> %v1, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %t2 = shufflevector <4 x double> %v2, <4 x double> %v3, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %t3 = shufflevector <4 x double> %v2, <4 x double> %v3, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %o0 = shufflevector <4 x double> %t0, <4 x double> %t2, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %o2 = shufflevector <4 x double> %t0, <4 x double> %t2, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %o1 = shufflevector <4 x double> %t1, <4 x double> %t3, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %o3 = shufflevector <4 x double> %t1, <4 x double> %t3, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %sv0 = insertelement <4 x double> poison, double %sign, i32 0
  %sv = shufflevector <4 x double> %sv0, <4 x double> poison, <4 x i32> zeroinitializer
  %i0 = fmul <4 x double> %o1, %sv
  %i1 = fmul <4 x double> %o3, %sv
  %dp1 = getelementptr i8, ptr %dst, i64 %ldd
  %dp2 = getelementptr i8, ptr %dp1, i64 %ldd
  %dp3 = getelementptr i8, ptr %dp2, i64 %ldd
  store <4 x double> %o0, ptr %dst, align 1
  store <4 x double> %o2, ptr %dp1, align 1
  store <4 x double> %i0, ptr %dp2, align 1
  store <4 x double> %i1, ptr %dp3, align 1
  ret void
}
    """,
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{ComplexF64},Int,Ptr{Float64},Int,Float64},
        src,
        lds,
        dst,
        ldd,
        sign,
    )
end

@inline function _cplx_transA4_f32!(
    src::Ptr{ComplexF32}, lds::Int, dst::Ptr{Float32}, ldd::Int, sign::Float32
)
    Base.llvmcall(
        (
            """
define void @entry(ptr %src, i64 %lds, ptr %dst, i64 %ldd, float %sign) alwaysinline {
top:
  %v0 = load <4 x float>, ptr %src, align 1
  %sp1 = getelementptr i8, ptr %src, i64 %lds
  %v1 = load <4 x float>, ptr %sp1, align 1
  %sp2 = getelementptr i8, ptr %sp1, i64 %lds
  %v2 = load <4 x float>, ptr %sp2, align 1
  %sp3 = getelementptr i8, ptr %sp2, i64 %lds
  %v3 = load <4 x float>, ptr %sp3, align 1
  %t0 = shufflevector <4 x float> %v0, <4 x float> %v1, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %t1 = shufflevector <4 x float> %v0, <4 x float> %v1, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %t2 = shufflevector <4 x float> %v2, <4 x float> %v3, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %t3 = shufflevector <4 x float> %v2, <4 x float> %v3, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %o0 = shufflevector <4 x float> %t0, <4 x float> %t2, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %o2 = shufflevector <4 x float> %t0, <4 x float> %t2, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %o1 = shufflevector <4 x float> %t1, <4 x float> %t3, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %o3 = shufflevector <4 x float> %t1, <4 x float> %t3, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %sv0 = insertelement <4 x float> poison, float %sign, i32 0
  %sv = shufflevector <4 x float> %sv0, <4 x float> poison, <4 x i32> zeroinitializer
  %i0 = fmul <4 x float> %o1, %sv
  %i1 = fmul <4 x float> %o3, %sv
  %dp1 = getelementptr i8, ptr %dst, i64 %ldd
  %dp2 = getelementptr i8, ptr %dp1, i64 %ldd
  %dp3 = getelementptr i8, ptr %dp2, i64 %ldd
  store <4 x float> %o0, ptr %dst, align 1
  store <4 x float> %o2, ptr %dp1, align 1
  store <4 x float> %i0, ptr %dp2, align 1
  store <4 x float> %i1, ptr %dp3, align 1
  ret void
}
    """,
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{ComplexF32},Int,Ptr{Float32},Int,Float32},
        src,
        lds,
        dst,
        ldd,
        sign,
    )
end

@inline function _cplx_transA3_f64!(
    src::Ptr{ComplexF64}, lds::Int, dst::Ptr{Float64}, ldd::Int, sign::Float64
)
    Base.llvmcall(
        (
            """
define void @entry(ptr %src, i64 %lds, ptr %dst, i64 %ldd, double %sign) alwaysinline {
top:
  %sp1 = getelementptr i8, ptr %src, i64 %lds
  %sp2 = getelementptr i8, ptr %sp1, i64 %lds
  %sp3 = getelementptr i8, ptr %sp2, i64 %lds
  %m0 = load <4 x double>, ptr %src, align 1
  %m1 = load <4 x double>, ptr %sp1, align 1
  %m2 = load <4 x double>, ptr %sp2, align 1
  %m3 = load <4 x double>, ptr %sp3, align 1
  %t0p = getelementptr i8, ptr %src, i64 32
  %t1p = getelementptr i8, ptr %sp1, i64 32
  %t2p = getelementptr i8, ptr %sp2, i64 32
  %t3p = getelementptr i8, ptr %sp3, i64 32
  %c0 = load <2 x double>, ptr %t0p, align 1
  %c1 = load <2 x double>, ptr %t1p, align 1
  %c2 = load <2 x double>, ptr %t2p, align 1
  %c3 = load <2 x double>, ptr %t3p, align 1
  %a01 = shufflevector <4 x double> %m0, <4 x double> %m1, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %a23 = shufflevector <4 x double> %m2, <4 x double> %m3, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %re0 = shufflevector <4 x double> %a01, <4 x double> %a23, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %re1 = shufflevector <4 x double> %a01, <4 x double> %a23, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %b01 = shufflevector <4 x double> %m0, <4 x double> %m1, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %b23 = shufflevector <4 x double> %m2, <4 x double> %m3, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %im0 = shufflevector <4 x double> %b01, <4 x double> %b23, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %im1 = shufflevector <4 x double> %b01, <4 x double> %b23, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %c01 = shufflevector <2 x double> %c0, <2 x double> %c1, <4 x i32> <i32 0, i32 2, i32 1, i32 3>
  %c23 = shufflevector <2 x double> %c2, <2 x double> %c3, <4 x i32> <i32 0, i32 2, i32 1, i32 3>
  %re2 = shufflevector <4 x double> %c01, <4 x double> %c23, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %im2 = shufflevector <4 x double> %c01, <4 x double> %c23, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %sv0 = insertelement <4 x double> poison, double %sign, i32 0
  %sv = shufflevector <4 x double> %sv0, <4 x double> poison, <4 x i32> zeroinitializer
  %si0 = fmul <4 x double> %im0, %sv
  %si1 = fmul <4 x double> %im1, %sv
  %si2 = fmul <4 x double> %im2, %sv
  %dp1 = getelementptr i8, ptr %dst, i64 %ldd
  %dp2 = getelementptr i8, ptr %dp1, i64 %ldd
  %dp3 = getelementptr i8, ptr %dp2, i64 %ldd
  %dp4 = getelementptr i8, ptr %dp3, i64 %ldd
  %dp5 = getelementptr i8, ptr %dp4, i64 %ldd
  store <4 x double> %re0, ptr %dst, align 1
  store <4 x double> %re1, ptr %dp1, align 1
  store <4 x double> %re2, ptr %dp2, align 1
  store <4 x double> %si0, ptr %dp3, align 1
  store <4 x double> %si1, ptr %dp4, align 1
  store <4 x double> %si2, ptr %dp5, align 1
  ret void
}
    """,
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{ComplexF64},Int,Ptr{Float64},Int,Float64},
        src,
        lds,
        dst,
        ldd,
        sign,
    )
end

@inline function _cplx_transA3_f32!(
    src::Ptr{ComplexF32}, lds::Int, dst::Ptr{Float32}, ldd::Int, sign::Float32
)
    Base.llvmcall(
        (
            """
define void @entry(ptr %src, i64 %lds, ptr %dst, i64 %ldd, float %sign) alwaysinline {
top:
  %sp1 = getelementptr i8, ptr %src, i64 %lds
  %sp2 = getelementptr i8, ptr %sp1, i64 %lds
  %sp3 = getelementptr i8, ptr %sp2, i64 %lds
  %m0 = load <4 x float>, ptr %src, align 1
  %m1 = load <4 x float>, ptr %sp1, align 1
  %m2 = load <4 x float>, ptr %sp2, align 1
  %m3 = load <4 x float>, ptr %sp3, align 1
  %t0p = getelementptr i8, ptr %src, i64 16
  %t1p = getelementptr i8, ptr %sp1, i64 16
  %t2p = getelementptr i8, ptr %sp2, i64 16
  %t3p = getelementptr i8, ptr %sp3, i64 16
  %c0 = load <2 x float>, ptr %t0p, align 1
  %c1 = load <2 x float>, ptr %t1p, align 1
  %c2 = load <2 x float>, ptr %t2p, align 1
  %c3 = load <2 x float>, ptr %t3p, align 1
  %a01 = shufflevector <4 x float> %m0, <4 x float> %m1, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %a23 = shufflevector <4 x float> %m2, <4 x float> %m3, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %re0 = shufflevector <4 x float> %a01, <4 x float> %a23, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %re1 = shufflevector <4 x float> %a01, <4 x float> %a23, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %b01 = shufflevector <4 x float> %m0, <4 x float> %m1, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %b23 = shufflevector <4 x float> %m2, <4 x float> %m3, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %im0 = shufflevector <4 x float> %b01, <4 x float> %b23, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %im1 = shufflevector <4 x float> %b01, <4 x float> %b23, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %c01 = shufflevector <2 x float> %c0, <2 x float> %c1, <4 x i32> <i32 0, i32 2, i32 1, i32 3>
  %c23 = shufflevector <2 x float> %c2, <2 x float> %c3, <4 x i32> <i32 0, i32 2, i32 1, i32 3>
  %re2 = shufflevector <4 x float> %c01, <4 x float> %c23, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %im2 = shufflevector <4 x float> %c01, <4 x float> %c23, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %sv0 = insertelement <4 x float> poison, float %sign, i32 0
  %sv = shufflevector <4 x float> %sv0, <4 x float> poison, <4 x i32> zeroinitializer
  %si0 = fmul <4 x float> %im0, %sv
  %si1 = fmul <4 x float> %im1, %sv
  %si2 = fmul <4 x float> %im2, %sv
  %dp1 = getelementptr i8, ptr %dst, i64 %ldd
  %dp2 = getelementptr i8, ptr %dp1, i64 %ldd
  %dp3 = getelementptr i8, ptr %dp2, i64 %ldd
  %dp4 = getelementptr i8, ptr %dp3, i64 %ldd
  %dp5 = getelementptr i8, ptr %dp4, i64 %ldd
  store <4 x float> %re0, ptr %dst, align 1
  store <4 x float> %re1, ptr %dp1, align 1
  store <4 x float> %re2, ptr %dp2, align 1
  store <4 x float> %si0, ptr %dp3, align 1
  store <4 x float> %si1, ptr %dp4, align 1
  store <4 x float> %si2, ptr %dp5, align 1
  ret void
}
    """,
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{ComplexF32},Int,Ptr{Float32},Int,Float32},
        src,
        lds,
        dst,
        ldd,
        sign,
    )
end

@inline _cplx_transA3!(::Type{ComplexF64}, src, lds, dst, ldd, sign) =
    _cplx_transA3_f64!(src, lds, dst, ldd, sign)
@inline _cplx_transA3!(::Type{ComplexF32}, src, lds, dst, ldd, sign) =
    _cplx_transA3_f32!(src, lds, dst, ldd, sign)

@inline function _cplx_transB4_f64!(
    src::Ptr{ComplexF64},
    lds::Int,
    dstR::Ptr{Float64},
    dstI::Ptr{Float64},
    ldd::Int,
    sign::Float64,
)
    Base.llvmcall(
        (
            """
define void @entry(ptr %src, i64 %lds, ptr %dstR, ptr %dstI, i64 %ldd, double %sign) alwaysinline {
top:
  %a0 = load <4 x double>, ptr %src, align 1
  %bp0 = getelementptr i8, ptr %src, i64 32
  %b0 = load <4 x double>, ptr %bp0, align 1
  %re0 = shufflevector <4 x double> %a0, <4 x double> %b0, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %im0 = shufflevector <4 x double> %a0, <4 x double> %b0, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  %sp1 = getelementptr i8, ptr %src, i64 %lds
  %a1 = load <4 x double>, ptr %sp1, align 1
  %bp1 = getelementptr i8, ptr %sp1, i64 32
  %b1 = load <4 x double>, ptr %bp1, align 1
  %re1 = shufflevector <4 x double> %a1, <4 x double> %b1, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %im1 = shufflevector <4 x double> %a1, <4 x double> %b1, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  %sp2 = getelementptr i8, ptr %sp1, i64 %lds
  %a2 = load <4 x double>, ptr %sp2, align 1
  %bp2 = getelementptr i8, ptr %sp2, i64 32
  %b2 = load <4 x double>, ptr %bp2, align 1
  %re2 = shufflevector <4 x double> %a2, <4 x double> %b2, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %im2 = shufflevector <4 x double> %a2, <4 x double> %b2, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  %sp3 = getelementptr i8, ptr %sp2, i64 %lds
  %a3 = load <4 x double>, ptr %sp3, align 1
  %bp3 = getelementptr i8, ptr %sp3, i64 32
  %b3 = load <4 x double>, ptr %bp3, align 1
  %re3 = shufflevector <4 x double> %a3, <4 x double> %b3, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %im3 = shufflevector <4 x double> %a3, <4 x double> %b3, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  %rt0 = shufflevector <4 x double> %re0, <4 x double> %re1, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %rt1 = shufflevector <4 x double> %re0, <4 x double> %re1, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %rt2 = shufflevector <4 x double> %re2, <4 x double> %re3, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %rt3 = shufflevector <4 x double> %re2, <4 x double> %re3, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %ro0 = shufflevector <4 x double> %rt0, <4 x double> %rt2, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %ro2 = shufflevector <4 x double> %rt0, <4 x double> %rt2, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %ro1 = shufflevector <4 x double> %rt1, <4 x double> %rt3, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %ro3 = shufflevector <4 x double> %rt1, <4 x double> %rt3, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %it0 = shufflevector <4 x double> %im0, <4 x double> %im1, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %it1 = shufflevector <4 x double> %im0, <4 x double> %im1, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %it2 = shufflevector <4 x double> %im2, <4 x double> %im3, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %it3 = shufflevector <4 x double> %im2, <4 x double> %im3, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %io0 = shufflevector <4 x double> %it0, <4 x double> %it2, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %io2 = shufflevector <4 x double> %it0, <4 x double> %it2, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %io1 = shufflevector <4 x double> %it1, <4 x double> %it3, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %io3 = shufflevector <4 x double> %it1, <4 x double> %it3, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %sv0 = insertelement <4 x double> poison, double %sign, i32 0
  %sv = shufflevector <4 x double> %sv0, <4 x double> poison, <4 x i32> zeroinitializer
  %is0 = fmul <4 x double> %io0, %sv
  %is1 = fmul <4 x double> %io1, %sv
  %is2 = fmul <4 x double> %io2, %sv
  %is3 = fmul <4 x double> %io3, %sv
  %dr1 = getelementptr i8, ptr %dstR, i64 %ldd
  %di1 = getelementptr i8, ptr %dstI, i64 %ldd
  %dr2 = getelementptr i8, ptr %dr1, i64 %ldd
  %di2 = getelementptr i8, ptr %di1, i64 %ldd
  %dr3 = getelementptr i8, ptr %dr2, i64 %ldd
  %di3 = getelementptr i8, ptr %di2, i64 %ldd
  store <4 x double> %ro0, ptr %dstR, align 1
  store <4 x double> %ro1, ptr %dr1, align 1
  store <4 x double> %ro2, ptr %dr2, align 1
  store <4 x double> %ro3, ptr %dr3, align 1
  store <4 x double> %is0, ptr %dstI, align 1
  store <4 x double> %is1, ptr %di1, align 1
  store <4 x double> %is2, ptr %di2, align 1
  store <4 x double> %is3, ptr %di3, align 1
  ret void
}
    """,
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{ComplexF64},Int,Ptr{Float64},Ptr{Float64},Int,Float64},
        src,
        lds,
        dstR,
        dstI,
        ldd,
        sign,
    )
end

@inline function _cplx_transB4_f32!(
    src::Ptr{ComplexF32},
    lds::Int,
    dstR::Ptr{Float32},
    dstI::Ptr{Float32},
    ldd::Int,
    sign::Float32,
)
    Base.llvmcall(
        (
            """
define void @entry(ptr %src, i64 %lds, ptr %dstR, ptr %dstI, i64 %ldd, float %sign) alwaysinline {
top:
  %a0 = load <8 x float>, ptr %src, align 1
  %re0 = shufflevector <8 x float> %a0, <8 x float> poison, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %im0 = shufflevector <8 x float> %a0, <8 x float> poison, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  %sp1 = getelementptr i8, ptr %src, i64 %lds
  %a1 = load <8 x float>, ptr %sp1, align 1
  %re1 = shufflevector <8 x float> %a1, <8 x float> poison, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %im1 = shufflevector <8 x float> %a1, <8 x float> poison, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  %sp2 = getelementptr i8, ptr %sp1, i64 %lds
  %a2 = load <8 x float>, ptr %sp2, align 1
  %re2 = shufflevector <8 x float> %a2, <8 x float> poison, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %im2 = shufflevector <8 x float> %a2, <8 x float> poison, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  %sp3 = getelementptr i8, ptr %sp2, i64 %lds
  %a3 = load <8 x float>, ptr %sp3, align 1
  %re3 = shufflevector <8 x float> %a3, <8 x float> poison, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %im3 = shufflevector <8 x float> %a3, <8 x float> poison, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  %rt0 = shufflevector <4 x float> %re0, <4 x float> %re1, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %rt1 = shufflevector <4 x float> %re0, <4 x float> %re1, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %rt2 = shufflevector <4 x float> %re2, <4 x float> %re3, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %rt3 = shufflevector <4 x float> %re2, <4 x float> %re3, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %ro0 = shufflevector <4 x float> %rt0, <4 x float> %rt2, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %ro2 = shufflevector <4 x float> %rt0, <4 x float> %rt2, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %ro1 = shufflevector <4 x float> %rt1, <4 x float> %rt3, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %ro3 = shufflevector <4 x float> %rt1, <4 x float> %rt3, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %it0 = shufflevector <4 x float> %im0, <4 x float> %im1, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %it1 = shufflevector <4 x float> %im0, <4 x float> %im1, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %it2 = shufflevector <4 x float> %im2, <4 x float> %im3, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  %it3 = shufflevector <4 x float> %im2, <4 x float> %im3, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  %io0 = shufflevector <4 x float> %it0, <4 x float> %it2, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %io2 = shufflevector <4 x float> %it0, <4 x float> %it2, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %io1 = shufflevector <4 x float> %it1, <4 x float> %it3, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %io3 = shufflevector <4 x float> %it1, <4 x float> %it3, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %sv0 = insertelement <4 x float> poison, float %sign, i32 0
  %sv = shufflevector <4 x float> %sv0, <4 x float> poison, <4 x i32> zeroinitializer
  %is0 = fmul <4 x float> %io0, %sv
  %is1 = fmul <4 x float> %io1, %sv
  %is2 = fmul <4 x float> %io2, %sv
  %is3 = fmul <4 x float> %io3, %sv
  %dr1 = getelementptr i8, ptr %dstR, i64 %ldd
  %di1 = getelementptr i8, ptr %dstI, i64 %ldd
  %dr2 = getelementptr i8, ptr %dr1, i64 %ldd
  %di2 = getelementptr i8, ptr %di1, i64 %ldd
  %dr3 = getelementptr i8, ptr %dr2, i64 %ldd
  %di3 = getelementptr i8, ptr %di2, i64 %ldd
  store <4 x float> %ro0, ptr %dstR, align 1
  store <4 x float> %ro1, ptr %dr1, align 1
  store <4 x float> %ro2, ptr %dr2, align 1
  store <4 x float> %ro3, ptr %dr3, align 1
  store <4 x float> %is0, ptr %dstI, align 1
  store <4 x float> %is1, ptr %di1, align 1
  store <4 x float> %is2, ptr %di2, align 1
  store <4 x float> %is3, ptr %di3, align 1
  ret void
}
    """,
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{ComplexF32},Int,Ptr{Float32},Ptr{Float32},Int,Float32},
        src,
        lds,
        dstR,
        dstI,
        ldd,
        sign,
    )
end

@inline function _cplx_transA4!(::Type{ComplexF64}, src, lds, dst, ldd, sign)
    _cplx_transA4_f64!(src, lds, dst, ldd, sign)
end
@inline function _cplx_transA4!(::Type{ComplexF32}, src, lds, dst, ldd, sign)
    _cplx_transA4_f32!(src, lds, dst, ldd, sign)
end
@inline function _cplx_transB4!(::Type{ComplexF64}, src, lds, dstR, dstI, ldd, sign)
    _cplx_transB4_f64!(src, lds, dstR, dstI, ldd, sign)
end
@inline function _cplx_transB4!(::Type{ComplexF32}, src, lds, dstR, dstI, ldd, sign)
    _cplx_transB4_f32!(src, lds, dstR, dstI, ldd, sign)
end

@inline function _split_cplx4!(pr::Ptr{Float64}, pi::Ptr{Float64}, src::Ptr{ComplexF64})
    Base.llvmcall(
        (
            """
    define void @entry(ptr %pr, ptr %pi, ptr %src) alwaysinline {
    top:
        %v0 = load <4 x double>, ptr %src, align 1
        %p1 = getelementptr i8, ptr %src, i64 32
        %v1 = load <4 x double>, ptr %p1, align 1
        %re = shufflevector <4 x double> %v0, <4 x double> %v1, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
        %im = shufflevector <4 x double> %v0, <4 x double> %v1, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
        store <4 x double> %re, ptr %pr, align 1
        store <4 x double> %im, ptr %pi, align 1
        ret void
    }
""",
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{Float64},Ptr{Float64},Ptr{ComplexF64}},
        pr,
        pi,
        src,
    )
end

@inline function _split_cplx8!(pr::Ptr{Float32}, pi::Ptr{Float32}, src::Ptr{ComplexF32})
    Base.llvmcall(
        (
            """
    define void @entry(ptr %pr, ptr %pi, ptr %src) alwaysinline {
    top:
        %v0 = load <8 x float>, ptr %src, align 1
        %p1 = getelementptr i8, ptr %src, i64 32
        %v1 = load <8 x float>, ptr %p1, align 1
        %re = shufflevector <8 x float> %v0, <8 x float> %v1, <8 x i32> <i32 0, i32 2, i32 4, i32 6, i32 8, i32 10, i32 12, i32 14>
        %im = shufflevector <8 x float> %v0, <8 x float> %v1, <8 x i32> <i32 1, i32 3, i32 5, i32 7, i32 9, i32 11, i32 13, i32 15>
        store <8 x float> %re, ptr %pr, align 1
        store <8 x float> %im, ptr %pi, align 1
        ret void
    }
""",
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{Float32},Ptr{Float32},Ptr{ComplexF32}},
        pr,
        pi,
        src,
    )
end

@inline _split_cplx!(::Type{ComplexF64}, pr, pi, src) = _split_cplx4!(pr, pi, src)
@inline _split_cplx!(::Type{ComplexF32}, pr, pi, src) = _split_cplx8!(pr, pi, src)

# ---------------------------------------------------------------------------
# AVX-512-width complex microkernels: pair two packed NR tiles into one
# 8-real-lane (ComplexF64) or 16-real-lane (ComplexF32) vector FMA.
# ---------------------------------------------------------------------------

@inline function _v8f64load2(p0::Ptr{Float64}, p1::Ptr{Float64})
    Base.llvmcall(
        (
            """
    define [8 x double] @entry(ptr %p0, ptr %p1) alwaysinline {
    top:
        %a = load <4 x double>, ptr %p0, align 1
        %b = load <4 x double>, ptr %p1, align 1
        %r0 = call <8 x double> @llvm.vector.insert.v8f64.v4f64(<8 x double> poison, <4 x double> %a, i64 0)
        %r1 = call <8 x double> @llvm.vector.insert.v8f64.v4f64(<8 x double> %r0, <4 x double> %b, i64 4)
        %a2 = alloca [8 x double], align 64
        store <8 x double> %r1, ptr %a2, align 64
        %out = load [8 x double], ptr %a2, align 64
        ret [8 x double] %out
    }
""",
            "entry",
        ),
        NTuple{8,Float64},
        Tuple{Ptr{Float64},Ptr{Float64}},
        p0,
        p1,
    )
end

@inline function _v8f64splat(x::Float64)
    Base.llvmcall(
        (
            """
    define [8 x double] @entry(double %x) alwaysinline {
    top:
        %v0 = insertelement <8 x double> poison, double %x, i32 0
        %r = shufflevector <8 x double> %v0, <8 x double> poison, <8 x i32> zeroinitializer
        %a = alloca [8 x double], align 64
        store <8 x double> %r, ptr %a, align 64
        %out = load [8 x double], ptr %a, align 64
        ret [8 x double] %out
    }
""",
            "entry",
        ),
        NTuple{8,Float64},
        Tuple{Float64},
        x,
    )
end

@inline function _v8f64fmadd(
    a::NTuple{8,Float64}, b::NTuple{8,Float64}, c::NTuple{8,Float64}
)
    Base.llvmcall(
        (
            """
    define [8 x double] @entry([8 x double] %a, [8 x double] %b, [8 x double] %c) alwaysinline {
    top:
        %at = alloca [8 x double], align 64
        store [8 x double] %a, ptr %at, align 64
        %av = load <8 x double>, ptr %at, align 64
        %bt = alloca [8 x double], align 64
        store [8 x double] %b, ptr %bt, align 64
        %bv = load <8 x double>, ptr %bt, align 64
        %ct = alloca [8 x double], align 64
        store [8 x double] %c, ptr %ct, align 64
        %cv = load <8 x double>, ptr %ct, align 64
        %r = call <8 x double> @llvm.fmuladd.v8f64(<8 x double> %av, <8 x double> %bv, <8 x double> %cv)
        store <8 x double> %r, ptr %at, align 64
        %out = load [8 x double], ptr %at, align 64
        ret [8 x double] %out
    }
""",
            "entry",
        ),
        NTuple{8,Float64},
        Tuple{NTuple{8,Float64},NTuple{8,Float64},NTuple{8,Float64}},
        a,
        b,
        c,
    )
end

@inline function _v8f64add(v::NTuple{8,Float64}, w::NTuple{8,Float64})
    Base.llvmcall(
        (
            """
    define [8 x double] @entry([8 x double] %a, [8 x double] %b) alwaysinline {
    top:
        %at = alloca [8 x double], align 64
        store [8 x double] %a, ptr %at, align 64
        %av = load <8 x double>, ptr %at, align 64
        %bt = alloca [8 x double], align 64
        store [8 x double] %b, ptr %bt, align 64
        %bv = load <8 x double>, ptr %bt, align 64
        %r = fadd <8 x double> %av, %bv
        store <8 x double> %r, ptr %at, align 64
        %out = load [8 x double], ptr %at, align 64
        ret [8 x double] %out
    }
""",
            "entry",
        ),
        NTuple{8,Float64},
        Tuple{NTuple{8,Float64},NTuple{8,Float64}},
        v,
        w,
    )
end

@inline function _v16f32load2(p0::Ptr{Float32}, p1::Ptr{Float32})
    Base.llvmcall(
        (
            """
    define [16 x float] @entry(ptr %p0, ptr %p1) alwaysinline {
    top:
        %a = load <8 x float>, ptr %p0, align 1
        %b = load <8 x float>, ptr %p1, align 1
        %r0 = call <16 x float> @llvm.vector.insert.v16f32.v8f32(<16 x float> poison, <8 x float> %a, i64 0)
        %r1 = call <16 x float> @llvm.vector.insert.v16f32.v8f32(<16 x float> %r0, <8 x float> %b, i64 8)
        %a2 = alloca [16 x float], align 64
        store <16 x float> %r1, ptr %a2, align 64
        %out = load [16 x float], ptr %a2, align 64
        ret [16 x float] %out
    }
""",
            "entry",
        ),
        NTuple{16,Float32},
        Tuple{Ptr{Float32},Ptr{Float32}},
        p0,
        p1,
    )
end

@inline function _v16f32splat(x::Float32)
    Base.llvmcall(
        (
            """
    define [16 x float] @entry(float %x) alwaysinline {
    top:
        %v0 = insertelement <16 x float> poison, float %x, i32 0
        %r = shufflevector <16 x float> %v0, <16 x float> poison, <16 x i32> zeroinitializer
        %a = alloca [16 x float], align 64
        store <16 x float> %r, ptr %a, align 64
        %out = load [16 x float], ptr %a, align 64
        ret [16 x float] %out
    }
""",
            "entry",
        ),
        NTuple{16,Float32},
        Tuple{Float32},
        x,
    )
end

@inline function _v16f32fmadd(
    a::NTuple{16,Float32}, b::NTuple{16,Float32}, c::NTuple{16,Float32}
)
    Base.llvmcall(
        (
            """
    define [16 x float] @entry([16 x float] %a, [16 x float] %b, [16 x float] %c) alwaysinline {
    top:
        %at = alloca [16 x float], align 64
        store [16 x float] %a, ptr %at, align 64
        %av = load <16 x float>, ptr %at, align 64
        %bt = alloca [16 x float], align 64
        store [16 x float] %b, ptr %bt, align 64
        %bv = load <16 x float>, ptr %bt, align 64
        %ct = alloca [16 x float], align 64
        store [16 x float] %c, ptr %ct, align 64
        %cv = load <16 x float>, ptr %ct, align 64
        %r = call <16 x float> @llvm.fmuladd.v16f32(<16 x float> %av, <16 x float> %bv, <16 x float> %cv)
        store <16 x float> %r, ptr %at, align 64
        %out = load [16 x float], ptr %at, align 64
        ret [16 x float] %out
    }
""",
            "entry",
        ),
        NTuple{16,Float32},
        Tuple{NTuple{16,Float32},NTuple{16,Float32},NTuple{16,Float32}},
        a,
        b,
        c,
    )
end

@inline function _v16f32add(v::NTuple{16,Float32}, w::NTuple{16,Float32})
    Base.llvmcall(
        (
            """
    define [16 x float] @entry([16 x float] %a, [16 x float] %b) alwaysinline {
    top:
        %at = alloca [16 x float], align 64
        store [16 x float] %a, ptr %at, align 64
        %av = load <16 x float>, ptr %at, align 64
        %bt = alloca [16 x float], align 64
        store [16 x float] %b, ptr %bt, align 64
        %bv = load <16 x float>, ptr %bt, align 64
        %r = fadd <16 x float> %av, %bv
        store <16 x float> %r, ptr %at, align 64
        %out = load [16 x float], ptr %at, align 64
        ret [16 x float] %out
    }
""",
            "entry",
        ),
        NTuple{16,Float32},
        Tuple{NTuple{16,Float32},NTuple{16,Float32}},
        v,
        w,
    )
end

@inline function _v8f64load(p::Ptr{Float64})
    Base.llvmcall(
        (
            """
    define [8 x double] @entry(ptr %p) alwaysinline {
    top:
        %v = load <8 x double>, ptr %p, align 1
        %a = alloca [8 x double], align 64
        store <8 x double> %v, ptr %a, align 64
        %out = load [8 x double], ptr %a, align 64
        ret [8 x double] %out
    }
""",
            "entry",
        ),
        NTuple{8,Float64},
        Tuple{Ptr{Float64}},
        p,
    )
end

@inline function _v8f64store!(p::Ptr{Float64}, v::NTuple{8,Float64})
    Base.llvmcall(
        (
            """
    define void @entry(ptr %p, [8 x double] %v) alwaysinline {
    top:
        %a = alloca [8 x double], align 64
        store [8 x double] %v, ptr %a, align 64
        %vv = load <8 x double>, ptr %a, align 64
        store <8 x double> %vv, ptr %p, align 1
        ret void
    }
""",
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{Float64},NTuple{8,Float64}},
        p,
        v,
    )
end

@inline function _v8f64mul(v::NTuple{8,Float64}, w::NTuple{8,Float64})
    Base.llvmcall(
        (
            """
    define [8 x double] @entry([8 x double] %a, [8 x double] %b) alwaysinline {
    top:
        %at = alloca [8 x double], align 64
        store [8 x double] %a, ptr %at, align 64
        %av = load <8 x double>, ptr %at, align 64
        %bt = alloca [8 x double], align 64
        store [8 x double] %b, ptr %bt, align 64
        %bv = load <8 x double>, ptr %bt, align 64
        %r = fmul <8 x double> %av, %bv
        store <8 x double> %r, ptr %at, align 64
        %out = load [8 x double], ptr %at, align 64
        ret [8 x double] %out
    }
""",
            "entry",
        ),
        NTuple{8,Float64},
        Tuple{NTuple{8,Float64},NTuple{8,Float64}},
        v,
        w,
    )
end

@inline function _v16f32load(p::Ptr{Float32})
    Base.llvmcall(
        (
            """
    define [16 x float] @entry(ptr %p) alwaysinline {
    top:
        %v = load <16 x float>, ptr %p, align 1
        %a = alloca [16 x float], align 64
        store <16 x float> %v, ptr %a, align 64
        %out = load [16 x float], ptr %a, align 64
        ret [16 x float] %out
    }
""",
            "entry",
        ),
        NTuple{16,Float32},
        Tuple{Ptr{Float32}},
        p,
    )
end

@inline function _v16f32store!(p::Ptr{Float32}, v::NTuple{16,Float32})
    Base.llvmcall(
        (
            """
    define void @entry(ptr %p, [16 x float] %v) alwaysinline {
    top:
        %a = alloca [16 x float], align 64
        store [16 x float] %v, ptr %a, align 64
        %vv = load <16 x float>, ptr %a, align 64
        store <16 x float> %vv, ptr %p, align 1
        ret void
    }
""",
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{Float32},NTuple{16,Float32}},
        p,
        v,
    )
end

@inline function _v16f32mul(v::NTuple{16,Float32}, w::NTuple{16,Float32})
    Base.llvmcall(
        (
            """
    define [16 x float] @entry([16 x float] %a, [16 x float] %b) alwaysinline {
    top:
        %at = alloca [16 x float], align 64
        store [16 x float] %a, ptr %at, align 64
        %av = load <16 x float>, ptr %at, align 64
        %bt = alloca [16 x float], align 64
        store [16 x float] %b, ptr %bt, align 64
        %bv = load <16 x float>, ptr %bt, align 64
        %r = fmul <16 x float> %av, %bv
        store <16 x float> %r, ptr %at, align 64
        %out = load [16 x float], ptr %at, align 64
        ret [16 x float] %out
    }
""",
            "entry",
        ),
        NTuple{16,Float32},
        Tuple{NTuple{16,Float32},NTuple{16,Float32}},
        v,
        w,
    )
end

@inline function _cplx_accum_wide_c64(
    apR::Ptr{Float64}, bpR0::Ptr{Float64}, bpR1::Ptr{Float64}, kcp::Int
)
    NR = 4
    MR = 3
    api = _padd(apR, MR * kcp)
    bpi0 = _padd(bpR0, kcp * NR)
    bpi1 = _padd(bpR1, kcp * NR)
    r1 = _padd(apR, kcp)
    r2 = _padd(apR, 2 * kcp)
    i1 = _padd(api, kcp)
    i2 = _padd(api, 2 * kcp)
    z = _v8f64splat(0.0)
    pr0 = z
    pi0 = z
    qr0 = z
    qi0 = z
    pr1 = z
    pi1 = z
    qr1 = z
    qi1 = z
    pr2 = z
    pi2 = z
    qr2 = z
    qi2 = z
    k = 0
    while k + 4 <= kcp
        Base.Cartesian.@nexprs 4 u -> begin
            kk = k + u - 1
            br = _v8f64load2(_padd(bpR0, kk * NR), _padd(bpR1, kk * NR))
            bi = _v8f64load2(_padd(bpi0, kk * NR), _padd(bpi1, kk * NR))
            ar = _v8f64splat(unsafe_load(apR, kk + 1))
            ai_s = unsafe_load(api, kk + 1)
            ai = _v8f64splat(ai_s)
            nai = _v8f64splat(-ai_s)
            pr0 = _v8f64fmadd(ar, br, pr0)
            pi0 = _v8f64fmadd(ar, bi, pi0)
            qr0 = _v8f64fmadd(nai, bi, qr0)
            qi0 = _v8f64fmadd(ai, br, qi0)
            ar = _v8f64splat(unsafe_load(r1, kk + 1))
            ai_s = unsafe_load(i1, kk + 1)
            ai = _v8f64splat(ai_s)
            nai = _v8f64splat(-ai_s)
            pr1 = _v8f64fmadd(ar, br, pr1)
            pi1 = _v8f64fmadd(ar, bi, pi1)
            qr1 = _v8f64fmadd(nai, bi, qr1)
            qi1 = _v8f64fmadd(ai, br, qi1)
            ar = _v8f64splat(unsafe_load(r2, kk + 1))
            ai_s = unsafe_load(i2, kk + 1)
            ai = _v8f64splat(ai_s)
            nai = _v8f64splat(-ai_s)
            pr2 = _v8f64fmadd(ar, br, pr2)
            pi2 = _v8f64fmadd(ar, bi, pi2)
            qr2 = _v8f64fmadd(nai, bi, qr2)
            qi2 = _v8f64fmadd(ai, br, qi2)
        end
        k += 4
    end
    while k < kcp
        br = _v8f64load2(_padd(bpR0, k * NR), _padd(bpR1, k * NR))
        bi = _v8f64load2(_padd(bpi0, k * NR), _padd(bpi1, k * NR))
        ar = _v8f64splat(unsafe_load(apR, k + 1))
        ai_s = unsafe_load(api, k + 1)
        ai = _v8f64splat(ai_s)
        nai = _v8f64splat(-ai_s)
        pr0 = _v8f64fmadd(ar, br, pr0)
        pi0 = _v8f64fmadd(ar, bi, pi0)
        qr0 = _v8f64fmadd(nai, bi, qr0)
        qi0 = _v8f64fmadd(ai, br, qi0)
        ar = _v8f64splat(unsafe_load(r1, k + 1))
        ai_s = unsafe_load(i1, k + 1)
        ai = _v8f64splat(ai_s)
        nai = _v8f64splat(-ai_s)
        pr1 = _v8f64fmadd(ar, br, pr1)
        pi1 = _v8f64fmadd(ar, bi, pi1)
        qr1 = _v8f64fmadd(nai, bi, qr1)
        qi1 = _v8f64fmadd(ai, br, qi1)
        ar = _v8f64splat(unsafe_load(r2, k + 1))
        ai_s = unsafe_load(i2, k + 1)
        ai = _v8f64splat(ai_s)
        nai = _v8f64splat(-ai_s)
        pr2 = _v8f64fmadd(ar, br, pr2)
        pi2 = _v8f64fmadd(ar, bi, pi2)
        qr2 = _v8f64fmadd(nai, bi, qr2)
        qi2 = _v8f64fmadd(ai, br, qi2)
        k += 1
    end
    return (
        _v8f64add(pr0, qr0),
        _v8f64add(pi0, qi0),
        _v8f64add(pr1, qr1),
        _v8f64add(pi1, qi1),
        _v8f64add(pr2, qr2),
        _v8f64add(pi2, qi2),
    )
end

@inline function _cplx_accum_wide_c32(
    apR::Ptr{Float32}, bpR0::Ptr{Float32}, bpR1::Ptr{Float32}, kcp::Int
)
    NR = 8
    MR = 3
    api = _padd(apR, MR * kcp)
    bpi0 = _padd(bpR0, kcp * NR)
    bpi1 = _padd(bpR1, kcp * NR)
    r1 = _padd(apR, kcp)
    r2 = _padd(apR, 2 * kcp)
    i1 = _padd(api, kcp)
    i2 = _padd(api, 2 * kcp)
    z = _v16f32splat(0.0f0)
    pr0 = z
    pi0 = z
    qr0 = z
    qi0 = z
    pr1 = z
    pi1 = z
    qr1 = z
    qi1 = z
    pr2 = z
    pi2 = z
    qr2 = z
    qi2 = z
    k = 0
    while k + 4 <= kcp
        Base.Cartesian.@nexprs 4 u -> begin
            kk = k + u - 1
            br = _v16f32load2(_padd(bpR0, kk * NR), _padd(bpR1, kk * NR))
            bi = _v16f32load2(_padd(bpi0, kk * NR), _padd(bpi1, kk * NR))
            ar = _v16f32splat(unsafe_load(apR, kk + 1))
            ai_s = unsafe_load(api, kk + 1)
            ai = _v16f32splat(ai_s)
            nai = _v16f32splat(-ai_s)
            pr0 = _v16f32fmadd(ar, br, pr0)
            pi0 = _v16f32fmadd(ar, bi, pi0)
            qr0 = _v16f32fmadd(nai, bi, qr0)
            qi0 = _v16f32fmadd(ai, br, qi0)
            ar = _v16f32splat(unsafe_load(r1, kk + 1))
            ai_s = unsafe_load(i1, kk + 1)
            ai = _v16f32splat(ai_s)
            nai = _v16f32splat(-ai_s)
            pr1 = _v16f32fmadd(ar, br, pr1)
            pi1 = _v16f32fmadd(ar, bi, pi1)
            qr1 = _v16f32fmadd(nai, bi, qr1)
            qi1 = _v16f32fmadd(ai, br, qi1)
            ar = _v16f32splat(unsafe_load(r2, kk + 1))
            ai_s = unsafe_load(i2, kk + 1)
            ai = _v16f32splat(ai_s)
            nai = _v16f32splat(-ai_s)
            pr2 = _v16f32fmadd(ar, br, pr2)
            pi2 = _v16f32fmadd(ar, bi, pi2)
            qr2 = _v16f32fmadd(nai, bi, qr2)
            qi2 = _v16f32fmadd(ai, br, qi2)
        end
        k += 4
    end
    while k < kcp
        br = _v16f32load2(_padd(bpR0, k * NR), _padd(bpR1, k * NR))
        bi = _v16f32load2(_padd(bpi0, k * NR), _padd(bpi1, k * NR))
        ar = _v16f32splat(unsafe_load(apR, k + 1))
        ai_s = unsafe_load(api, k + 1)
        ai = _v16f32splat(ai_s)
        nai = _v16f32splat(-ai_s)
        pr0 = _v16f32fmadd(ar, br, pr0)
        pi0 = _v16f32fmadd(ar, bi, pi0)
        qr0 = _v16f32fmadd(nai, bi, qr0)
        qi0 = _v16f32fmadd(ai, br, qi0)
        ar = _v16f32splat(unsafe_load(r1, k + 1))
        ai_s = unsafe_load(i1, k + 1)
        ai = _v16f32splat(ai_s)
        nai = _v16f32splat(-ai_s)
        pr1 = _v16f32fmadd(ar, br, pr1)
        pi1 = _v16f32fmadd(ar, bi, pi1)
        qr1 = _v16f32fmadd(nai, bi, qr1)
        qi1 = _v16f32fmadd(ai, br, qi1)
        ar = _v16f32splat(unsafe_load(r2, k + 1))
        ai_s = unsafe_load(i2, k + 1)
        ai = _v16f32splat(ai_s)
        nai = _v16f32splat(-ai_s)
        pr2 = _v16f32fmadd(ar, br, pr2)
        pi2 = _v16f32fmadd(ar, bi, pi2)
        qr2 = _v16f32fmadd(nai, bi, qr2)
        qi2 = _v16f32fmadd(ai, br, qi2)
        k += 1
    end
    return (
        _v16f32add(pr0, qr0),
        _v16f32add(pi0, qi0),
        _v16f32add(pr1, qr1),
        _v16f32add(pi1, qi1),
        _v16f32add(pr2, qr2),
        _v16f32add(pi2, qi2),
    )
end

@inline function _ukernel_cplx_full_wide!(
    ::Type{ComplexF64},
    apR::Ptr{Float64},
    bpR0::Ptr{Float64},
    bpR1::Ptr{Float64},
    c::Ptr{ComplexF64},
    ldc::Int,
    kcp::Int,
)
    cr0, ci0, cr1, ci1, cr2, ci2 = _cplx_accum_wide_c64(apR, bpR0, bpR1, kcp)
    _store_cplx_row!(ComplexF64, c, cr0, ci0, 0)
    _store_cplx_row!(ComplexF64, _padd(c, ldc), cr1, ci1, 0)
    _store_cplx_row!(ComplexF64, _padd(c, 2 * ldc), cr2, ci2, 0)
    return nothing
end

@inline function _ukernel_cplx_full_wide!(
    ::Type{ComplexF32},
    apR::Ptr{Float32},
    bpR0::Ptr{Float32},
    bpR1::Ptr{Float32},
    c::Ptr{ComplexF32},
    ldc::Int,
    kcp::Int,
)
    cr0, ci0, cr1, ci1, cr2, ci2 = _cplx_accum_wide_c32(apR, bpR0, bpR1, kcp)
    _store_cplx_row!(ComplexF32, c, cr0, ci0, 0)
    _store_cplx_row!(ComplexF32, _padd(c, ldc), cr1, ci1, 0)
    _store_cplx_row!(ComplexF32, _padd(c, 2 * ldc), cr2, ci2, 0)
    return nothing
end

@inline function _cplx_accum_c64(apR::Ptr{Float64}, bpR::Ptr{Float64}, kcp::Int)
    NR = 4
    MR = 3
    api = _padd(apR, MR * kcp)
    bpi = _padd(bpR, kcp * NR)
    r1 = _padd(apR, kcp)
    r2 = _padd(apR, 2 * kcp)
    i1 = _padd(api, kcp)
    i2 = _padd(api, 2 * kcp)
    z = _v4splat(0.0)
    pr0 = z
    pi0 = z
    qr0 = z
    qi0 = z
    pr1 = z
    pi1 = z
    qr1 = z
    qi1 = z
    pr2 = z
    pi2 = z
    qr2 = z
    qi2 = z
    k = 0
    while k + 4 <= kcp
        Base.Cartesian.@nexprs 4 u -> begin
            kk = k + u - 1
            br = _v4load(_padd(bpR, kk * NR))
            bi = _v4load(_padd(bpi, kk * NR))
            ar = _v4splat(unsafe_load(apR, kk + 1))
            ai_s = unsafe_load(api, kk + 1)
            ai = _v4splat(ai_s)
            nai = _v4splat(-ai_s)
            pr0 = _v4fmadd(ar, br, pr0)
            pi0 = _v4fmadd(ar, bi, pi0)
            qr0 = _v4fmadd(nai, bi, qr0)
            qi0 = _v4fmadd(ai, br, qi0)
            ar = _v4splat(unsafe_load(r1, kk + 1))
            ai_s = unsafe_load(i1, kk + 1)
            ai = _v4splat(ai_s)
            nai = _v4splat(-ai_s)
            pr1 = _v4fmadd(ar, br, pr1)
            pi1 = _v4fmadd(ar, bi, pi1)
            qr1 = _v4fmadd(nai, bi, qr1)
            qi1 = _v4fmadd(ai, br, qi1)
            ar = _v4splat(unsafe_load(r2, kk + 1))
            ai_s = unsafe_load(i2, kk + 1)
            ai = _v4splat(ai_s)
            nai = _v4splat(-ai_s)
            pr2 = _v4fmadd(ar, br, pr2)
            pi2 = _v4fmadd(ar, bi, pi2)
            qr2 = _v4fmadd(nai, bi, qr2)
            qi2 = _v4fmadd(ai, br, qi2)
        end
        k += 4
    end
    while k < kcp
        br = _v4load(_padd(bpR, k * NR))
        bi = _v4load(_padd(bpi, k * NR))
        ar = _v4splat(unsafe_load(apR, k + 1))
        ai_s = unsafe_load(api, k + 1)
        ai = _v4splat(ai_s)
        nai = _v4splat(-ai_s)
        pr0 = _v4fmadd(ar, br, pr0)
        pi0 = _v4fmadd(ar, bi, pi0)
        qr0 = _v4fmadd(nai, bi, qr0)
        qi0 = _v4fmadd(ai, br, qi0)
        ar = _v4splat(unsafe_load(r1, k + 1))
        ai_s = unsafe_load(i1, k + 1)
        ai = _v4splat(ai_s)
        nai = _v4splat(-ai_s)
        pr1 = _v4fmadd(ar, br, pr1)
        pi1 = _v4fmadd(ar, bi, pi1)
        qr1 = _v4fmadd(nai, bi, qr1)
        qi1 = _v4fmadd(ai, br, qi1)
        ar = _v4splat(unsafe_load(r2, k + 1))
        ai_s = unsafe_load(i2, k + 1)
        ai = _v4splat(ai_s)
        nai = _v4splat(-ai_s)
        pr2 = _v4fmadd(ar, br, pr2)
        pi2 = _v4fmadd(ar, bi, pi2)
        qr2 = _v4fmadd(nai, bi, qr2)
        qi2 = _v4fmadd(ai, br, qi2)
        k += 1
    end
    return (
        _v4add(pr0, qr0),
        _v4add(pi0, qi0),
        _v4add(pr1, qr1),
        _v4add(pi1, qi1),
        _v4add(pr2, qr2),
        _v4add(pi2, qi2),
    )
end

@inline function _cplx_accum_c32(apR::Ptr{Float32}, bpR::Ptr{Float32}, kcp::Int)
    NR = 8
    MR = 3
    api = _padd(apR, MR * kcp)
    bpi = _padd(bpR, kcp * NR)
    r1 = _padd(apR, kcp)
    r2 = _padd(apR, 2 * kcp)
    i1 = _padd(api, kcp)
    i2 = _padd(api, 2 * kcp)
    z = _v8splat(0.0f0)
    pr0 = z
    pi0 = z
    qr0 = z
    qi0 = z
    pr1 = z
    pi1 = z
    qr1 = z
    qi1 = z
    pr2 = z
    pi2 = z
    qr2 = z
    qi2 = z
    k = 0
    while k + 4 <= kcp
        Base.Cartesian.@nexprs 4 u -> begin
            kk = k + u - 1
            br = _v8load(_padd(bpR, kk * NR))
            bi = _v8load(_padd(bpi, kk * NR))
            ar = _v8splat(unsafe_load(apR, kk + 1))
            ai_s = unsafe_load(api, kk + 1)
            ai = _v8splat(ai_s)
            nai = _v8splat(-ai_s)
            pr0 = _v8fmadd(ar, br, pr0)
            pi0 = _v8fmadd(ar, bi, pi0)
            qr0 = _v8fmadd(nai, bi, qr0)
            qi0 = _v8fmadd(ai, br, qi0)
            ar = _v8splat(unsafe_load(r1, kk + 1))
            ai_s = unsafe_load(i1, kk + 1)
            ai = _v8splat(ai_s)
            nai = _v8splat(-ai_s)
            pr1 = _v8fmadd(ar, br, pr1)
            pi1 = _v8fmadd(ar, bi, pi1)
            qr1 = _v8fmadd(nai, bi, qr1)
            qi1 = _v8fmadd(ai, br, qi1)
            ar = _v8splat(unsafe_load(r2, kk + 1))
            ai_s = unsafe_load(i2, kk + 1)
            ai = _v8splat(ai_s)
            nai = _v8splat(-ai_s)
            pr2 = _v8fmadd(ar, br, pr2)
            pi2 = _v8fmadd(ar, bi, pi2)
            qr2 = _v8fmadd(nai, bi, qr2)
            qi2 = _v8fmadd(ai, br, qi2)
        end
        k += 4
    end
    while k < kcp
        br = _v8load(_padd(bpR, k * NR))
        bi = _v8load(_padd(bpi, k * NR))
        ar = _v8splat(unsafe_load(apR, k + 1))
        ai_s = unsafe_load(api, k + 1)
        ai = _v8splat(ai_s)
        nai = _v8splat(-ai_s)
        pr0 = _v8fmadd(ar, br, pr0)
        pi0 = _v8fmadd(ar, bi, pi0)
        qr0 = _v8fmadd(nai, bi, qr0)
        qi0 = _v8fmadd(ai, br, qi0)
        ar = _v8splat(unsafe_load(r1, k + 1))
        ai_s = unsafe_load(i1, k + 1)
        ai = _v8splat(ai_s)
        nai = _v8splat(-ai_s)
        pr1 = _v8fmadd(ar, br, pr1)
        pi1 = _v8fmadd(ar, bi, pi1)
        qr1 = _v8fmadd(nai, bi, qr1)
        qi1 = _v8fmadd(ai, br, qi1)
        ar = _v8splat(unsafe_load(r2, k + 1))
        ai_s = unsafe_load(i2, k + 1)
        ai = _v8splat(ai_s)
        nai = _v8splat(-ai_s)
        pr2 = _v8fmadd(ar, br, pr2)
        pi2 = _v8fmadd(ar, bi, pi2)
        qr2 = _v8fmadd(nai, bi, qr2)
        qi2 = _v8fmadd(ai, br, qi2)
        k += 1
    end
    return (
        _v8add(pr0, qr0),
        _v8add(pi0, qi0),
        _v8add(pr1, qr1),
        _v8add(pi1, qi1),
        _v8add(pr2, qr2),
        _v8add(pi2, qi2),
    )
end

@inline function _ukernel_cplx_full!(
    ::Type{ComplexF64},
    apR::Ptr{Float64},
    bpR::Ptr{Float64},
    c::Ptr{ComplexF64},
    ldc::Int,
    kcp::Int,
)
    cr0, ci0, cr1, ci1, cr2, ci2 = _cplx_accum_c64(apR, bpR, kcp)
    _store_cplx_row!(ComplexF64, c, cr0, ci0, 0)
    _store_cplx_row!(ComplexF64, _padd(c, ldc), cr1, ci1, 0)
    _store_cplx_row!(ComplexF64, _padd(c, 2 * ldc), cr2, ci2, 0)
    return nothing
end

@inline function _ukernel_cplx_full!(
    ::Type{ComplexF32},
    apR::Ptr{Float32},
    bpR::Ptr{Float32},
    c::Ptr{ComplexF32},
    ldc::Int,
    kcp::Int,
)
    cr0, ci0, cr1, ci1, cr2, ci2 = _cplx_accum_c32(apR, bpR, kcp)
    _store_cplx_row!(ComplexF32, c, cr0, ci0, 0)
    _store_cplx_row!(ComplexF32, _padd(c, ldc), cr1, ci1, 0)
    _store_cplx_row!(ComplexF32, _padd(c, 2 * ldc), cr2, ci2, 0)
    return nothing
end

@generated function _store_cplx_group_masked!(
    ::Type{T},
    crow::Ptr{T},
    re::NTuple{N,R},
    im::NTuple{N,R},
    off::Int,
    cols::Int,
    gi::Int,
    col_base::Int,
    mode::Int,
) where {R,T<:Complex{R},N}
    ex = Expr[]
    for lane in 1:N
        joff = lane - 1
        push!(
            ex,
            quote
                j = off + $joff
                if j < cols
                    gj = col_base + j
                    if !((mode == 1 && gi < gj) || (mode == 2 && gi > gj))
                        p = _padd(crow, j)
                        old = unsafe_load(p)
                        unsafe_store!(p, $T(real(old) + re[$lane], imag(old) + im[$lane]))
                    end
                end
            end,
        )
    end
    return Expr(:block, Expr(:meta, :inline), ex..., :(return nothing))
end

@inline function _ukernel_cplx_partial_f64!(
    ::Type{ComplexF64},
    apR::Ptr{Float64},
    bpR::Ptr{Float64},
    c::Ptr{ComplexF64},
    ldc::Int,
    kcp::Int,
    rows::Int,
    cols::Int,
    row_base::Int,
    col_base::Int,
    mode::Int,
)
    acc = _cplx_accum_c64(apR, bpR, kcp)
    for i in 0:(rows - 1)
        gi = row_base + i
        crow = _padd(c, i * ldc)
        re = i == 0 ? acc[1] : (i == 1 ? acc[3] : acc[5])
        im = i == 0 ? acc[2] : (i == 1 ? acc[4] : acc[6])
        _store_cplx_group_masked!(ComplexF64, crow, re, im, 0, cols, gi, col_base, mode)
    end
    return nothing
end

@inline function _ukernel_cplx_partial_f32!(
    ::Type{ComplexF32},
    apR::Ptr{Float32},
    bpR::Ptr{Float32},
    c::Ptr{ComplexF32},
    ldc::Int,
    kcp::Int,
    rows::Int,
    cols::Int,
    row_base::Int,
    col_base::Int,
    mode::Int,
)
    acc = _cplx_accum_c32(apR, bpR, kcp)
    for i in 0:(rows - 1)
        gi = row_base + i
        crow = _padd(c, i * ldc)
        re = i == 0 ? acc[1] : (i == 1 ? acc[3] : acc[5])
        im = i == 0 ? acc[2] : (i == 1 ? acc[4] : acc[6])
        _store_cplx_group_masked!(ComplexF32, crow, re, im, 0, cols, gi, col_base, mode)
    end
    return nothing
end

@inline function _ukernel_cplx_partial_simd!(
    ::Type{T},
    apR::Ptr{R},
    bpR::Ptr{R},
    c::Ptr{T},
    ldc::Int,
    kcp::Int,
    rows::Int,
    cols::Int,
    row_base::Int,
    col_base::Int,
    mode::Int,
) where {T,R}
    if T === ComplexF64
        _ukernel_cplx_partial_f64!(
            T, apR, bpR, c, ldc, kcp, rows, cols, row_base, col_base, mode
        )
    else
        _ukernel_cplx_partial_f32!(
            T, apR, bpR, c, ldc, kcp, rows, cols, row_base, col_base, mode
        )
    end
    return nothing
end

@inline function _cplx_tile_kernel_fast!(
    ::Type{T},
    ctx::_GemmCtx{T},
    ap::Ptr,
    bp::Ptr,
    cptr::Ptr{T},
    kcp::Int,
    rows::Int,
    cols::Int,
    gi::Int,
    gj::Int,
) where {T}
    MRv = _mr(T)
    NRv = _nr(T)
    if ctx.mode == 0
        if rows == MRv && cols == NRv
            _ukernel_cplx_full!(T, ap, bp, cptr, ctx.ldc, kcp)
        else
            _ukernel_cplx_partial_simd!(
                T, ap, bp, cptr, ctx.ldc, kcp, rows, cols, gi, gj, 0
            )
        end
    else
        if gi + rows > gj
            full = gi >= gj + cols - 1
            if full && rows == MRv && cols == NRv
                _ukernel_cplx_full!(T, ap, bp, cptr, ctx.ldc, kcp)
            elseif full
                _ukernel_cplx_partial_simd!(
                    T, ap, bp, cptr, ctx.ldc, kcp, rows, cols, gi, gj, 0
                )
            else
                _ukernel_cplx_partial_simd!(
                    T, ap, bp, cptr, ctx.ldc, kcp, rows, cols, gi, gj, 1
                )
            end
        end
    end
    return nothing
end

# The upper-triangle path is kept out of line: inlining a third copy of the
# large complex kernel into the strip driver made LLVM spill heavily and cut
# upper-triangle throughput by ~30%. As a standalone kernel it matches mode 1.
@noinline function _cplx_tile_kernel_upper!(
    ::Type{T},
    ctx::_GemmCtx{T},
    ap::Ptr,
    bp::Ptr,
    cptr::Ptr{T},
    kcp::Int,
    rows::Int,
    cols::Int,
    gi::Int,
    gj::Int,
) where {T}
    MRv = _mr(T)
    NRv = _nr(T)
    if gi < gj + cols
        full = gi + rows - 1 <= gj
        if full && rows == MRv && cols == NRv
            _ukernel_cplx_full!(T, ap, bp, cptr, ctx.ldc, kcp)
        elseif full
            _ukernel_cplx_partial_simd!(
                T, ap, bp, cptr, ctx.ldc, kcp, rows, cols, gi, gj, 0
            )
        else
            _ukernel_cplx_partial_simd!(
                T, ap, bp, cptr, ctx.ldc, kcp, rows, cols, gi, gj, 2
            )
        end
    end
    return nothing
end

@inline function _cplx_tile_kernel!(
    ::Type{T},
    ctx::_GemmCtx{T},
    ap::Ptr,
    bp::Ptr,
    cptr::Ptr{T},
    kcp::Int,
    rows::Int,
    cols::Int,
    gi::Int,
    gj::Int,
) where {T}
    mode = ctx.mode
    if mode == 2
        _cplx_tile_kernel_upper!(T, ctx, ap, bp, cptr, kcp, rows, cols, gi, gj)
    elseif mode == 0 || mode == 1
        # `_cplx_tile_kernel_fast!` handles full (0) and lower (1) tiles only.
        _cplx_tile_kernel_fast!(T, ctx, ap, bp, cptr, kcp, rows, cols, gi, gj)
    else
        _throw_bad_gemm_mode(mode)
    end
    return nothing
end

@noinline _throw_bad_gemm_mode(mode) =
    throw(ArgumentError("invalid GEMM triangle mode $mode (expected 0, 1 or 2)"))

@inline function _cplx_pair_kernel!(
    ::Type{T},
    ctx::_GemmCtx{T},
    ap::Ptr{R},
    bp0::Ptr{R},
    bp1::Ptr{R},
    cptr::Ptr{T},
    kcp::Int,
    rows::Int,
    NRv::Int,
    gi::Int,
    gj::Int,
) where {T,R}
    MRv = _mr(T)
    if rows == MRv
        if ctx.mode == 0 ||
            (ctx.mode == 1 && gi >= gj + 2 * NRv - 1) ||
            (ctx.mode == 2 && gi + rows - 1 <= gj)
            _ukernel_cplx_full_wide!(T, ap, bp0, bp1, cptr, ctx.ldc, kcp)
            return nothing
        end
    end
    _cplx_tile_kernel!(T, ctx, ap, bp0, cptr, kcp, rows, NRv, gi, gj)
    _cplx_tile_kernel!(T, ctx, ap, bp1, _padd(cptr, NRv), kcp, rows, NRv, gi, gj + NRv)
    return nothing
end

@inline function _pack_a_cplx!(
    ::Type{T},
    apR::Ptr{R},
    a::Ptr{T},
    lda::Int,
    ic::Int,
    mc::Int,
    pc::Int,
    kc::Int,
    alpha::T,
    kcp::Int,
    asym::Bool,
    aherm::Bool,
    atr::Bool,
    acj::Bool,
    upper::Bool,
) where {T,R}
    _pack_a_cplx_flags!(
        T,
        apR,
        a,
        lda,
        ic,
        mc,
        pc,
        kc,
        alpha,
        kcp,
        Val(asym),
        Val(aherm),
        Val(atr),
        Val(acj),
        Val(upper),
    )
    return nothing
end

@inline function _pack_a_cplx_flags!(
    ::Type{T},
    apR::Ptr{R},
    a::Ptr{T},
    lda::Int,
    ic::Int,
    mc::Int,
    pc::Int,
    kc::Int,
    alpha::T,
    kcp::Int,
    ::Val{ASYM},
    ::Val{AHERM},
    ::Val{ATR},
    ::Val{ACJ},
    ::Val{UPPER},
) where {T,R,ASYM,AHERM,ATR,ACJ,UPPER}
    MRv = _mr(T)
    VW = _rvw(T)
    base_i = MRv * kcp
    # A conjugated symmetric operand takes the generic path below.
    if ASYM && !ACJ
        arscale = alpha != one(T)
        sign = AHERM ? -one(R) : one(R)
        ir = 0
        while ir < mc
            rows = min(MRv, mc - ir)
            panel = _padd(apR, ((div(ir, MRv)) * MRv * kcp) * 2)
            full_panel = rows == MRv
            kfull = 0
            if full_panel
                if !UPPER
                    kfull = min(kc, max(0, (ic + ir + MRv - 1) - pc + 1))
                    nvec = div(kc - kfull, 4)
                    kvec_end = kfull + 4 * nvec
                else
                    pe = min(kc, max(0, (ic + ir) - pc))
                    kvec_end = pe - (pe % 4)
                end
            else
                kfull = 0
                kvec_end = 0
            end
            for i in 0:(rows - 1)
                gi = ic + ir + i
                rrow = _padd(panel, i * kcp)
                irow = _padd(panel, base_i + i * kcp)
                if !UPPER
                    ks0 = 0
                    ks1 = min(kc, max(0, gi - pc + 1))
                    kr0 = ks1
                    kr1 = full_panel ? kfull : kc
                    if kr0 > kr1
                        kr1 = kr0
                    end
                else
                    ks0 = min(kc, max(0, gi - pc))
                    ks1 = kc
                    kr0 = full_panel ? kvec_end : 0
                    kr1 = ks0
                    if kr0 > kr1
                        kr0 = kr1
                    end
                end
                k = ks0
                if ks1 > ks0
                    src = _padd(a, gi * lda + pc + ks0)
                    while k + VW <= ks1
                        _split_cplx!(T, _padd(rrow, k), _padd(irow, k), _padd(src, k - ks0))
                        k += VW
                    end
                    while k < ks1
                        v = unsafe_load(src, k - ks0 + 1)
                        unsafe_store!(rrow, real(v), k + 1)
                        unsafe_store!(irow, imag(v), k + 1)
                        k += 1
                    end
                end
                for kk in kr0:(kr1 - 1)
                    v = unsafe_load(_padd(a, (pc + kk) * lda + gi))
                    if AHERM
                        v = _cj(v)
                    end
                    unsafe_store!(rrow, real(v), kk + 1)
                    unsafe_store!(irow, imag(v), kk + 1)
                end
                if AHERM && gi >= pc && gi < pc + kc
                    unsafe_store!(irow, zero(R), gi - pc + 1)
                end
            end
            if full_panel
                if !UPPER
                    kk = kfull
                    while kk + 4 <= kc
                        src = _padd(a, (pc + kk) * lda + ic + ir)
                        _cplx_transA3!(
                            T, src, lda * sizeof(T), _padd(panel, kk), kcp * sizeof(R), sign
                        )
                        kk += 4
                    end
                    for k2 in kk:(kc - 1)
                        for i in 0:(MRv - 1)
                            gi = ic + ir + i
                            v = unsafe_load(_padd(a, (pc + k2) * lda + gi))
                            if AHERM
                                v = _cj(v)
                            end
                            unsafe_store!(_padd(panel, i * kcp), real(v), k2 + 1)
                            unsafe_store!(_padd(panel, base_i + i * kcp), imag(v), k2 + 1)
                        end
                    end
                else
                    kk = 0
                    while kk + 4 <= kvec_end
                        src = _padd(a, (pc + kk) * lda + ic + ir)
                        _cplx_transA3!(
                            T, src, lda * sizeof(T), _padd(panel, kk), kcp * sizeof(R), sign
                        )
                        kk += 4
                    end
                end
            end
            if arscale
                ar = real(alpha)
                ai = imag(alpha)
                for i in 0:(rows - 1)
                    rrow = _padd(panel, i * kcp)
                    irow = _padd(panel, base_i + i * kcp)
                    k2 = 0
                    while k2 + 4 <= kc
                        re_v = _vload(Val(4), _padd(rrow, k2))
                        im_v = _vload(Val(4), _padd(irow, k2))
                        nre = _vsub(_vscale(ar, re_v), _vscale(ai, im_v))
                        nim = _vadd(_vscale(ai, re_v), _vscale(ar, im_v))
                        _vstore!(Val(4), _padd(rrow, k2), nre)
                        _vstore!(Val(4), _padd(irow, k2), nim)
                        k2 += 4
                    end
                    while k2 < kc
                        re = unsafe_load(rrow, k2 + 1)
                        im = unsafe_load(irow, k2 + 1)
                        unsafe_store!(rrow, ar * re - ai * im, k2 + 1)
                        unsafe_store!(irow, ai * re + ar * im, k2 + 1)
                        k2 += 1
                    end
                end
            end
            for i in 0:(rows - 1)
                rrow = _padd(panel, i * kcp)
                irow = _padd(panel, base_i + i * kcp)
                for kp in kc:(kcp - 1)
                    unsafe_store!(rrow, zero(R), kp + 1)
                    unsafe_store!(irow, zero(R), kp + 1)
                end
            end
            for i in rows:(MRv - 1)
                rrow = _padd(panel, i * kcp)
                irow = _padd(panel, base_i + i * kcp)
                for kp in 0:(kcp - 1)
                    unsafe_store!(rrow, zero(R), kp + 1)
                    unsafe_store!(irow, zero(R), kp + 1)
                end
            end
            ir += MRv
        end
        return nothing
    end
    if !ASYM && ATR
        sign = ACJ ? -one(R) : one(R)
        arscale = alpha != one(T)
        ir = 0
        while ir < mc
            rows = min(MRv, mc - ir)
            panel = _padd(apR, ((div(ir, MRv)) * MRv * kcp) * 2)
            if rows == MRv
                kk = 0
                while kk + 4 <= kc
                    src = _padd(a, (pc + kk) * lda + ic + ir)
                    _cplx_transA3!(
                        T, src, lda * sizeof(T), _padd(panel, kk), kcp * sizeof(R), sign
                    )
                    kk += 4
                end
                for i in 0:(MRv - 1)
                    rrow = _padd(panel, i * kcp)
                    irow = _padd(panel, base_i + i * kcp)
                    for k in kk:(kc - 1)
                        raw = unsafe_load(_padd(a, (pc + k) * lda + ic + ir + i))
                        v = ACJ ? _cj(raw) : raw
                        unsafe_store!(rrow, real(v), k + 1)
                        unsafe_store!(irow, imag(v), k + 1)
                    end
                end
                if arscale
                    ar = real(alpha)
                    ai = imag(alpha)
                    for i in 0:(MRv - 1)
                        rrow = _padd(panel, i * kcp)
                        irow = _padd(panel, base_i + i * kcp)
                        k2 = 0
                        while k2 + 4 <= kc
                            re_v = _vload(Val(4), _padd(rrow, k2))
                            im_v = _vload(Val(4), _padd(irow, k2))
                            nre = _vsub(_vscale(ar, re_v), _vscale(ai, im_v))
                            nim = _vadd(_vscale(ai, re_v), _vscale(ar, im_v))
                            _vstore!(Val(4), _padd(rrow, k2), nre)
                            _vstore!(Val(4), _padd(irow, k2), nim)
                            k2 += 4
                        end
                        while k2 < kc
                            re = unsafe_load(rrow, k2 + 1)
                            im = unsafe_load(irow, k2 + 1)
                            unsafe_store!(rrow, ar * re - ai * im, k2 + 1)
                            unsafe_store!(irow, ai * re + ar * im, k2 + 1)
                            k2 += 1
                        end
                    end
                end
            else
                for i in 0:(rows - 1)
                    rrow = _padd(panel, i * kcp)
                    irow = _padd(panel, base_i + i * kcp)
                    for k in 0:(kc - 1)
                        raw = unsafe_load(_padd(a, (pc + k) * lda + ic + ir + i))
                        v = ACJ ? _cj(raw) : raw
                        if arscale
                            v = alpha * v
                        end
                        unsafe_store!(rrow, real(v), k + 1)
                        unsafe_store!(irow, imag(v), k + 1)
                    end
                end
            end
            for i in 0:(MRv - 1)
                rrow = _padd(panel, i * kcp)
                irow = _padd(panel, base_i + i * kcp)
                for kp in kc:(kcp - 1)
                    unsafe_store!(rrow, zero(R), kp + 1)
                    unsafe_store!(irow, zero(R), kp + 1)
                end
            end
            ir += MRv
        end
        return nothing
    end
    ir = 0
    while ir < mc
        rows = min(MRv, mc - ir)
        panel = _padd(apR, ((div(ir, MRv)) * MRv * kcp) * 2)
        if !ASYM && !ACJ && alpha == one(T)
            if !ATR
                for i in 0:(rows - 1)
                    gi = ic + ir + i
                    rrow = _padd(panel, i * kcp)
                    irow = _padd(panel, base_i + i * kcp)
                    src = _padd(a, gi * lda + pc)
                    k = 0
                    while k + VW <= kc
                        _split_cplx!(T, _padd(rrow, k), _padd(irow, k), _padd(src, k))
                        k += VW
                    end
                    while k < kc
                        v = unsafe_load(_padd(src, k))
                        unsafe_store!(rrow, real(v), k + 1)
                        unsafe_store!(irow, imag(v), k + 1)
                        k += 1
                    end
                    for kk in kc:(kcp - 1)
                        unsafe_store!(rrow, zero(R), kk + 1)
                        unsafe_store!(irow, zero(R), kk + 1)
                    end
                end
            else
                for i in 0:(rows - 1)
                    gi = ic + ir + i
                    rrow = _padd(panel, i * kcp)
                    irow = _padd(panel, base_i + i * kcp)
                    for k in 0:(kc - 1)
                        v = unsafe_load(_padd(a, (pc + k) * lda + gi))
                        unsafe_store!(rrow, real(v), k + 1)
                        unsafe_store!(irow, imag(v), k + 1)
                    end
                    for kk in kc:(kcp - 1)
                        unsafe_store!(rrow, zero(R), kk + 1)
                        unsafe_store!(irow, zero(R), kk + 1)
                    end
                end
            end
        else
            for i in 0:(rows - 1)
                gi = ic + ir + i
                rrow = _padd(panel, i * kcp)
                irow = _padd(panel, base_i + i * kcp)
                for k in 0:(kc - 1)
                    gk = pc + k
                    raw = if ASYM
                        _sym_read(T, a, lda, gi, gk, UPPER, AHERM)
                    elseif !ATR
                        unsafe_load(_padd(a, gi * lda + gk))
                    else
                        unsafe_load(_padd(a, gk * lda + gi))
                    end
                    v = ACJ ? _cj(raw) : raw
                    if alpha != one(T)
                        v = alpha * v
                    end
                    unsafe_store!(rrow, real(v), k + 1)
                    unsafe_store!(irow, imag(v), k + 1)
                end
                for kk in kc:(kcp - 1)
                    unsafe_store!(rrow, zero(R), kk + 1)
                    unsafe_store!(irow, zero(R), kk + 1)
                end
            end
        end
        ir += MRv
    end
    return nothing
end

@inline function _pack_b_cplx!(
    ::Type{T},
    bpR::Ptr{R},
    b::Ptr{T},
    ldb::Int,
    pc::Int,
    kc::Int,
    jc::Int,
    nj::Int,
    kcp::Int,
    bsym::Bool,
    bherm::Bool,
    btr::Bool,
    bcj::Bool,
    upper::Bool,
) where {T,R}
    _pack_b_cplx_flags!(
        T,
        bpR,
        b,
        ldb,
        pc,
        kc,
        jc,
        nj,
        kcp,
        Val(bsym),
        Val(bherm),
        Val(btr),
        Val(bcj),
        Val(upper),
    )
    return nothing
end

@inline function _pack_b_cplx_flags!(
    ::Type{T},
    bpR::Ptr{R},
    b::Ptr{T},
    ldb::Int,
    pc::Int,
    kc::Int,
    jc::Int,
    nj::Int,
    kcp::Int,
    ::Val{BSYM},
    ::Val{BHERM},
    ::Val{BTR},
    ::Val{BCJ},
    ::Val{UPPER},
) where {T,R,BSYM,BHERM,BTR,BCJ,UPPER}
    NRv = _nr(T)
    VW = _rvw(T)
    if BSYM && !BCJ
        jr = 0
        while jr < nj
            panel = _padd(bpR, ((div(jr, NRv)) * NRv * kcp) * 2)
            if jr + NRv <= nj
                for k in 0:(kc - 1)
                    gk = pc + k
                    rrow = _padd(panel, k * NRv)
                    irow = _padd(panel, kcp * NRv + k * NRv)
                    if !UPPER
                        ce = min(NRv, max(0, gk - (jc + jr) + 1))
                        cs = 0
                        refl0 = ce
                        refl1 = NRv
                    else
                        cs = min(NRv, max(0, gk - (jc + jr)))
                        ce = NRv
                        refl0 = 0
                        refl1 = cs
                    end
                    ccol = cs
                    if ce > cs
                        src = _padd(b, gk * ldb + jc + jr + cs)
                        while ccol + VW <= ce
                            _split_cplx!(
                                T,
                                _padd(rrow, ccol),
                                _padd(irow, ccol),
                                _padd(src, ccol - cs),
                            )
                            ccol += VW
                        end
                        while ccol < ce
                            v = unsafe_load(src, ccol - cs + 1)
                            unsafe_store!(rrow, real(v), ccol + 1)
                            unsafe_store!(irow, imag(v), ccol + 1)
                            ccol += 1
                        end
                    end
                    for c in refl0:(refl1 - 1)
                        v = unsafe_load(_padd(b, (jc + jr + c) * ldb + gk))
                        if BHERM
                            v = _cj(v)
                        end
                        unsafe_store!(rrow, real(v), c + 1)
                        unsafe_store!(irow, imag(v), c + 1)
                    end
                    if BHERM && gk >= jc + jr && gk < jc + jr + NRv
                        unsafe_store!(irow, zero(R), gk - (jc + jr) + 1)
                    end
                end
            else
                for k in 0:(kc - 1)
                    rrow = _padd(panel, k * NRv)
                    irow = _padd(panel, kcp * NRv + k * NRv)
                    for c in 0:(NRv - 1)
                        if jr + c < nj
                            v = _sym_read(T, b, ldb, pc + k, jc + jr + c, UPPER, BHERM)
                            unsafe_store!(rrow, real(v), c + 1)
                            unsafe_store!(irow, imag(v), c + 1)
                        else
                            unsafe_store!(rrow, zero(R), c + 1)
                            unsafe_store!(irow, zero(R), c + 1)
                        end
                    end
                end
            end
            for kk in kc:(kcp - 1)
                rrow = _padd(panel, kk * NRv)
                irow = _padd(panel, kcp * NRv + kk * NRv)
                for c in 0:(NRv - 1)
                    unsafe_store!(rrow, zero(R), c + 1)
                    unsafe_store!(irow, zero(R), c + 1)
                end
            end
            jr += NRv
        end
        return nothing
    end
    if !BSYM && BTR
        sign = BCJ ? -one(R) : one(R)
        jr = 0
        while jr < nj
            panel = _padd(bpR, ((div(jr, NRv)) * NRv * kcp) * 2)
            if jr + NRv <= nj
                c0 = 0
                while c0 < NRv
                    kk = 0
                    while kk + 4 <= kc
                        src = _padd(b, (jc + jr + c0) * ldb + pc + kk)
                        dstR = _padd(panel, kk * NRv + c0)
                        dstI = _padd(panel, kcp * NRv + kk * NRv + c0)
                        _cplx_transB4!(
                            T, src, ldb * sizeof(T), dstR, dstI, NRv * sizeof(R), sign
                        )
                        kk += 4
                    end
                    for c in 0:3
                        for k in kk:(kc - 1)
                            raw = unsafe_load(_padd(b, (jc + jr + c0 + c) * ldb + pc + k))
                            v = BCJ ? _cj(raw) : raw
                            unsafe_store!(panel, real(v), k * NRv + c0 + c + 1)
                            unsafe_store!(panel, imag(v), kcp * NRv + k * NRv + c0 + c + 1)
                        end
                    end
                    c0 += 4
                end
            else
                for k in 0:(kc - 1)
                    rrow = _padd(panel, k * NRv)
                    irow = _padd(panel, kcp * NRv + k * NRv)
                    for c in 0:(NRv - 1)
                        if jr + c < nj
                            raw = unsafe_load(_padd(b, (jc + jr + c) * ldb + pc + k))
                            v = BCJ ? _cj(raw) : raw
                            unsafe_store!(rrow, real(v), c + 1)
                            unsafe_store!(irow, imag(v), c + 1)
                        else
                            unsafe_store!(rrow, zero(R), c + 1)
                            unsafe_store!(irow, zero(R), c + 1)
                        end
                    end
                end
            end
            for kk in kc:(kcp - 1)
                rrow = _padd(panel, kk * NRv)
                irow = _padd(panel, kcp * NRv + kk * NRv)
                for c in 0:(NRv - 1)
                    unsafe_store!(rrow, zero(R), c + 1)
                    unsafe_store!(irow, zero(R), c + 1)
                end
            end
            jr += NRv
        end
        return nothing
    end
    jr = 0
    while jr < nj
        panel = _padd(bpR, ((div(jr, NRv)) * NRv * kcp) * 2)
        if !BSYM && !BTR && !BCJ && jr + NRv <= nj
            for k in 0:(kc - 1)
                src = _padd(b, (pc + k) * ldb + jc + jr)
                rrow = _padd(panel, k * NRv)
                irow = _padd(panel, kcp * NRv + k * NRv)
                q = 0
                while q + VW <= NRv
                    _split_cplx!(T, _padd(rrow, q), _padd(irow, q), _padd(src, q))
                    q += VW
                end
            end
            for kk in kc:(kcp - 1)
                rrow = _padd(panel, kk * NRv)
                irow = _padd(panel, kcp * NRv + kk * NRv)
                for c in 0:(NRv - 1)
                    unsafe_store!(rrow, zero(R), c + 1)
                    unsafe_store!(irow, zero(R), c + 1)
                end
            end
        else
            for k in 0:(kc - 1)
                rrow = _padd(panel, k * NRv)
                irow = _padd(panel, kcp * NRv + k * NRv)
                for c in 0:(NRv - 1)
                    if jr + c < nj
                        gk = pc + k
                        gj = jc + jr + c
                        raw = if BSYM
                            _sym_read(T, b, ldb, gk, gj, UPPER, BHERM)
                        elseif !BTR
                            unsafe_load(_padd(b, gk * ldb + gj))
                        else
                            unsafe_load(_padd(b, gj * ldb + gk))
                        end
                        v = BCJ ? _cj(raw) : raw
                        unsafe_store!(rrow, real(v), c + 1)
                        unsafe_store!(irow, imag(v), c + 1)
                    else
                        unsafe_store!(rrow, zero(R), c + 1)
                        unsafe_store!(irow, zero(R), c + 1)
                    end
                end
            end
            for kk in kc:(kcp - 1)
                rrow = _padd(panel, kk * NRv)
                irow = _padd(panel, kcp * NRv + kk * NRv)
                for c in 0:(NRv - 1)
                    unsafe_store!(rrow, zero(R), c + 1)
                    unsafe_store!(irow, zero(R), c + 1)
                end
            end
        end
        jr += NRv
    end
    return nothing
end

function _gemm_strip_range_cplx!(
    ::Type{T},
    ctx::_GemmCtx{T},
    worker::Int,
    nworkers::Int,
    jc::Int,
    c0::Int,
    c1::Int,
    bstride::Int,
) where {T}
    # Balanced triangular strips can exceed the worker's fixed packed-B
    # slot: process them in slot-wide sub-strips.
    if c1 - c0 > bstride
        s0 = c0
        while s0 < c1
            s1 = min(c1, s0 + bstride)
            _gemm_strip_range_cplx!(T, ctx, worker, nworkers, jc, s0, s1, bstride)
            s0 = s1
        end
        return nothing
    end
    R = _real_type(T)
    MCv = _mc(T)
    MRv = _mr(T)
    NRv = _nr(T)
    KCv = _kc(T)
    KCPT = _kcp(T)
    ku = _kunroll(T)
    wnj = c1 - c0
    bprC = _padd(ctx.bp, worker * KCPT * bstride)
    bprR = _as_realptr(R, bprC)
    aprC = _padd(ctx.ap, worker * MCv * KCPT)
    aprR = _as_realptr(R, aprC)
    pc = 0
    while pc < ctx.k
        kc = min(KCv, ctx.k - pc)
        kcp = _align_up(kc, ku)
        _pack_b_cplx!(
            T,
            bprR,
            ctx.b,
            ctx.ldb,
            pc,
            kc,
            jc + c0,
            wnj,
            kcp,
            ctx.bsym,
            ctx.bherm,
            ctx.btr,
            ctx.bcj,
            ctx.upper,
        )
        ic = if ctx.mode == 0
            0
        elseif ctx.mode == 1
            ((jc + c0) ÷ MRv) * MRv
        else
            0
        end
        row_limit = ctx.mode == 2 ? min(ctx.m, _align_up(jc + c1, MRv)) : ctx.m
        while ic < row_limit
            mc = min(MCv, row_limit - ic)
            _pack_a_cplx!(
                T,
                aprR,
                ctx.a,
                ctx.lda,
                ic,
                mc,
                pc,
                kc,
                ctx.alpha,
                kcp,
                ctx.asym,
                ctx.aherm,
                ctx.atr,
                ctx.acj,
                ctx.upper,
            )
            jr = 0
            while jr < wnj
                cols = min(NRv, wnj - jr)
                gj = jc + c0 + jr
                bpanel = _padd(bprR, jr * kcp * 2)
                if _HAS_AVX512[] && cols == NRv && jr + 2 * NRv <= wnj
                    bpanel2 = _padd(bpanel, NRv * kcp * 2)
                    ir = 0
                    while ir < mc
                        rows = min(MRv, mc - ir)
                        gi = ic + ir
                        apanel = _padd(aprR, ir * kcp * 2)
                        cptr = _padd(ctx.c, gi * ctx.ldc + gj)
                        _cplx_pair_kernel!(
                            T, ctx, apanel, bpanel, bpanel2, cptr, kcp, rows, NRv, gi, gj
                        )
                        ir += MRv
                    end
                    jr += 2 * NRv
                else
                    ir = 0
                    while ir < mc
                        rows = min(MRv, mc - ir)
                        gi = ic + ir
                        apanel = _padd(aprR, ir * kcp * 2)
                        cptr = _padd(ctx.c, gi * ctx.ldc + gj)
                        _cplx_tile_kernel!(
                            T, ctx, apanel, bpanel, cptr, kcp, rows, cols, gi, gj
                        )
                        ir += MRv
                    end
                    jr += NRv
                end
            end
            ic += MCv
        end
        pc += KCv
    end
    return nothing
end

@inline function _tri_tile_weight(mode::Int, m::Int, jc::Int, nj::Int, NRv::Int, k::Int)
    cstart = k * NRv
    cend = min(nj, cstart + NRv)
    width = cend - cstart
    if mode == 2
        return width * min(m, jc + cend)
    else
        return width * max(1, m - (jc + cstart))
    end
end

function _tri_worker_cols(
    mode::Int, m::Int, jc::Int, nj::Int, NRv::Int, nworkers::Int, worker::Int
)
    Tt = cld(nj, NRv)
    Wtot = 0
    for k in 0:(Tt - 1)
        Wtot += _tri_tile_weight(mode, m, jc, nj, NRv, k)
    end
    target0 = Int(div(widemul(Wtot, worker), nworkers))
    target1 = Int(div(widemul(Wtot, worker + 1), nworkers))
    k0 = 0
    acc = 0
    while k0 < Tt && acc < target0
        acc += _tri_tile_weight(mode, m, jc, nj, NRv, k0)
        k0 += 1
    end
    k1 = k0
    while k1 < Tt && acc < target1
        acc += _tri_tile_weight(mode, m, jc, nj, NRv, k1)
        k1 += 1
    end
    return min(nj, k0 * NRv), min(nj, k1 * NRv)
end

function _gemm_strip_worker_cplx!(
    ::Type{T}, ctx::_GemmCtx{T}, worker::Int, nworkers::Int
) where {T}
    NCv = _nc(T)
    NRv = _nr(T)
    bstride = _align_up(cld(NCv, nworkers), NRv)
    jc = 0
    while jc < ctx.n
        nj = min(NCv, ctx.n - jc)
        if ctx.mode == 0 || nworkers <= 1
            c0 = div(nj * worker, nworkers)
            c1 = div(nj * (worker + 1), nworkers)
            if c0 < c1
                _gemm_strip_range_cplx!(T, ctx, worker, nworkers, jc, c0, c1, bstride)
            end
        else
            c0, c1 = _tri_worker_cols(ctx.mode, ctx.m, jc, nj, NRv, nworkers, worker)
            if c0 < c1
                _gemm_strip_range_cplx!(T, ctx, worker, nworkers, jc, c0, c1, bstride)
            end
        end
        jc += NCv
    end
    return nothing
end

function _gemm_strip_range!(
    ::Type{T},
    ctx::_GemmCtx{T},
    worker::Int,
    nworkers::Int,
    jc::Int,
    c0::Int,
    c1::Int,
    bstride::Int,
) where {T}
    # Balanced triangular strips can exceed the worker's fixed packed-B
    # slot: process them in slot-wide sub-strips.
    if c1 - c0 > bstride
        s0 = c0
        while s0 < c1
            s1 = min(c1, s0 + bstride)
            _gemm_strip_range!(T, ctx, worker, nworkers, jc, s0, s1, bstride)
            s0 = s1
        end
        return nothing
    end
    MCv = _mc(T)
    MRv = _mr(T)
    NRv = _nr(T)
    KCv = _kc(T)
    KCPT = _kcp(T)
    ku = _kunroll(T)
    wnj = c1 - c0
    bpw = _padd(ctx.bp, worker * KCPT * bstride)
    apr = _padd(ctx.ap, worker * MCv * KCPT)
    pc = 0
    while pc < ctx.k
        kc = min(KCv, ctx.k - pc)
        kcp = _align_up(kc, ku)
        if ctx.bsym
            _pack_b_sym!(
                T, bpw, ctx.b, ctx.ldb, pc, kc, jc + c0, wnj, kcp, ctx.upper, ctx.bherm
            )
        else
            _pack_b_general!(
                T, bpw, ctx.b, ctx.ldb, pc, kc, jc + c0, wnj, kcp, ctx.btr, ctx.bcj
            )
        end
        if ctx.mode == 0
            ic = 0
        elseif ctx.mode == 1
            ic = ((jc + c0) ÷ MRv) * MRv
        else
            ic = 0
        end
        row_limit = ctx.mode == 2 ? min(ctx.m, _align_up(jc + c1, MRv)) : ctx.m
        while ic < row_limit
            mc = min(MCv, row_limit - ic)
            if ctx.asym
                _pack_a_sym!(
                    T,
                    apr,
                    ctx.a,
                    ctx.lda,
                    ic,
                    mc,
                    pc,
                    kc,
                    ctx.alpha,
                    kcp,
                    ctx.upper,
                    ctx.aherm,
                )
            else
                _pack_a_general!(
                    T, apr, ctx.a, ctx.lda, ic, mc, pc, kc, ctx.alpha, kcp, ctx.atr, ctx.acj
                )
            end
            jr = 0
            while jr < wnj
                cols = min(NRv, wnj - jr)
                gj = jc + c0 + jr
                bpptr = _padd(bpw, jr * kcp)
                ir = 0
                while ir < mc
                    rows = min(MRv, mc - ir)
                    gi = ic + ir
                    apptr = _padd(apr, ir * kcp)
                    cptr = _padd(ctx.c, gi * ctx.ldc + gj)
                    if ctx.mode == 0
                        if rows == MRv && cols == NRv && _use_simd(T)
                            _ukernel_full!(T, apptr, bpptr, cptr, ctx.ldc, kcp)
                        elseif _use_simd(T)
                            _ukernel_partial_simd!(
                                T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, gi, gj, 0
                            )
                        else
                            _ukernel_packed_generic!(
                                T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, gi, gj, 0
                            )
                        end
                    elseif ctx.mode == 1
                        if gi + rows <= gj
                            # tile strictly above the lower triangle
                        elseif gi >= gj + cols - 1
                            if rows == MRv && cols == NRv && _use_simd(T)
                                _ukernel_full!(T, apptr, bpptr, cptr, ctx.ldc, kcp)
                            elseif _use_simd(T)
                                _ukernel_partial_simd!(
                                    T,
                                    apptr,
                                    bpptr,
                                    cptr,
                                    ctx.ldc,
                                    kcp,
                                    rows,
                                    cols,
                                    gi,
                                    gj,
                                    0,
                                )
                            else
                                _ukernel_packed_generic!(
                                    T,
                                    apptr,
                                    bpptr,
                                    cptr,
                                    ctx.ldc,
                                    kcp,
                                    rows,
                                    cols,
                                    gi,
                                    gj,
                                    0,
                                )
                            end
                        elseif _use_simd(T)
                            _ukernel_partial_simd!(
                                T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, gi, gj, 1
                            )
                        else
                            _ukernel_packed_generic!(
                                T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, gi, gj, 1
                            )
                        end
                    else
                        if gi >= gj + cols
                            # tile strictly below the upper triangle
                        elseif gi + rows - 1 <= gj
                            if rows == MRv && cols == NRv && _use_simd(T)
                                _ukernel_full!(T, apptr, bpptr, cptr, ctx.ldc, kcp)
                            elseif _use_simd(T)
                                _ukernel_partial_simd!(
                                    T,
                                    apptr,
                                    bpptr,
                                    cptr,
                                    ctx.ldc,
                                    kcp,
                                    rows,
                                    cols,
                                    gi,
                                    gj,
                                    0,
                                )
                            else
                                _ukernel_packed_generic!(
                                    T,
                                    apptr,
                                    bpptr,
                                    cptr,
                                    ctx.ldc,
                                    kcp,
                                    rows,
                                    cols,
                                    gi,
                                    gj,
                                    0,
                                )
                            end
                        elseif _use_simd(T)
                            _ukernel_partial_simd!(
                                T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, gi, gj, 2
                            )
                        else
                            _ukernel_packed_generic!(
                                T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, gi, gj, 2
                            )
                        end
                    end
                    ir += MRv
                end
                jr += NRv
            end
            ic += MCv
        end
        pc += KCv
    end
    return nothing
end

function _gemm_strip_worker!(
    ::Type{T}, ctx::_GemmCtx{T}, worker::Int, nworkers::Int
) where {T}
    if _is_complex_fast(T)
        _gemm_strip_worker_cplx!(T, ctx, worker, nworkers)
        return nothing
    end
    NCv = _nc(T)
    NRv = _nr(T)
    bstride = _align_up(cld(NCv, nworkers), NRv)
    jc = 0
    while jc < ctx.n
        nj = min(NCv, ctx.n - jc)
        if ctx.mode == 0 || nworkers <= 1
            c0 = div(nj * worker, nworkers)
            c1 = div(nj * (worker + 1), nworkers)
            if c0 < c1
                _gemm_strip_range!(T, ctx, worker, nworkers, jc, c0, c1, bstride)
            end
        else
            c0, c1 = _tri_worker_cols(ctx.mode, ctx.m, jc, nj, NRv, nworkers, worker)
            if c0 < c1
                _gemm_strip_range!(T, ctx, worker, nworkers, jc, c0, c1, bstride)
            end
        end
        jc += NCv
    end
    return nothing
end

function _gemm_coop_range_cplx!(
    ::Type{T},
    ctx::_GemmCtx{T},
    worker::Int,
    nworkers::Int,
    jc::Int,
    c0::Int,
    c1::Int,
    bstride::Int,
    pc::Int,
    kc::Int,
    kcp::Int,
) where {T}
    # Balanced triangular strips can exceed the worker's fixed packed-B
    # slot: process them in slot-wide sub-strips.
    if c1 - c0 > bstride
        s0 = c0
        while s0 < c1
            s1 = min(c1, s0 + bstride)
            _gemm_coop_range_cplx!(
                T, ctx, worker, nworkers, jc, s0, s1, bstride, pc, kc, kcp
            )
            s0 = s1
        end
        return nothing
    end
    R = _real_type(T)
    MRv = _mr(T)
    NRv = _nr(T)
    KCPT = _kcp(T)
    MCv = _mc(T)
    wnj = c1 - c0
    bprC = _padd(ctx.bp, worker * KCPT * bstride)
    bprR = _as_realptr(R, bprC)
    apRbase = _as_realptr(R, ctx.ap)
    _pack_b_cplx!(
        T,
        bprR,
        ctx.b,
        ctx.ldb,
        pc,
        kc,
        jc + c0,
        wnj,
        kcp,
        ctx.bsym,
        ctx.bherm,
        ctx.btr,
        ctx.bcj,
        ctx.upper,
    )
    if ctx.mode == 0
        gstart = 0
        glimit = ctx.m
    elseif ctx.mode == 1
        gstart = div(jc + c0, MRv) * MRv
        glimit = ctx.m
    else
        gstart = 0
        glimit = min(ctx.m, _align_up(jc + c1, MRv))
    end
    gstart >= glimit && return nothing
    gb = gstart
    while gb < glimit
        ge = min(gb + MCv, glimit)
        jr = 0
        while jr < wnj
            cols = min(NRv, wnj - jr)
            gj = jc + c0 + jr
            bpanel = _padd(bprR, jr * kcp * 2)
            if _HAS_AVX512[] && cols == NRv && jr + 2 * NRv <= wnj
                bpanel2 = _padd(bpanel, NRv * kcp * 2)
                g = gb
                while g < ge
                    rows = min(MRv, ctx.m - g)
                    apanel = _padd(apRbase, g * kcp * 2)
                    cptr = _padd(ctx.c, g * ctx.ldc + gj)
                    _cplx_pair_kernel!(
                        T, ctx, apanel, bpanel, bpanel2, cptr, kcp, rows, NRv, g, gj
                    )
                    g += MRv
                end
                jr += 2 * NRv
            else
                g = gb
                while g < ge
                    rows = min(MRv, ctx.m - g)
                    apanel = _padd(apRbase, g * kcp * 2)
                    cptr = _padd(ctx.c, g * ctx.ldc + gj)
                    _cplx_tile_kernel!(T, ctx, apanel, bpanel, cptr, kcp, rows, cols, g, gj)
                    g += MRv
                end
                jr += NRv
            end
        end
        gb += MCv
    end
    return nothing
end

function _gemm_coop_range!(
    ::Type{T},
    ctx::_GemmCtx{T},
    worker::Int,
    nworkers::Int,
    jc::Int,
    c0::Int,
    c1::Int,
    bstride::Int,
    pc::Int,
    kc::Int,
    kcp::Int,
) where {T}
    # Balanced triangular strips can exceed the worker's fixed packed-B
    # slot: process them in slot-wide sub-strips.
    if c1 - c0 > bstride
        s0 = c0
        while s0 < c1
            s1 = min(c1, s0 + bstride)
            _gemm_coop_range!(T, ctx, worker, nworkers, jc, s0, s1, bstride, pc, kc, kcp)
            s0 = s1
        end
        return nothing
    end
    MRv = _mr(T)
    NRv = _nr(T)
    KCPT = _kcp(T)
    MCv = _mc(T)
    wnj = c1 - c0
    bpw = _padd(ctx.bp, worker * KCPT * bstride)
    if ctx.bsym
        _pack_b_sym!(
            T, bpw, ctx.b, ctx.ldb, pc, kc, jc + c0, wnj, kcp, ctx.upper, ctx.bherm
        )
    else
        _pack_b_general!(
            T, bpw, ctx.b, ctx.ldb, pc, kc, jc + c0, wnj, kcp, ctx.btr, ctx.bcj
        )
    end
    if ctx.mode == 0
        gstart = 0
        glimit = ctx.m
    elseif ctx.mode == 1
        gstart = div(jc + c0, MRv) * MRv
        glimit = ctx.m
    else
        gstart = 0
        glimit = min(ctx.m, _align_up(jc + c1, MRv))
    end
    gstart >= glimit && return nothing
    gb = gstart
    while gb < glimit
        ge = min(gb + MCv, glimit)
        jr = 0
        while jr < wnj
            cols = min(NRv, wnj - jr)
            gj = jc + c0 + jr
            bpptr = _padd(bpw, jr * kcp)
            g = gb
            while g < ge
                rows = min(MRv, ctx.m - g)
                apptr = _padd(ctx.ap, g * kcp)
                cptr = _padd(ctx.c, g * ctx.ldc + gj)
                if ctx.mode == 0
                    if rows == MRv && cols == NRv && _use_simd(T)
                        _ukernel_full!(T, apptr, bpptr, cptr, ctx.ldc, kcp)
                    elseif _use_simd(T)
                        _ukernel_partial_simd!(
                            T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, g, gj, 0
                        )
                    else
                        _ukernel_packed_generic!(
                            T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, g, gj, 0
                        )
                    end
                elseif ctx.mode == 1
                    if g + rows <= gj
                    elseif g >= gj + cols - 1
                        if rows == MRv && cols == NRv && _use_simd(T)
                            _ukernel_full!(T, apptr, bpptr, cptr, ctx.ldc, kcp)
                        elseif _use_simd(T)
                            _ukernel_partial_simd!(
                                T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, g, gj, 0
                            )
                        else
                            _ukernel_packed_generic!(
                                T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, g, gj, 0
                            )
                        end
                    elseif _use_simd(T)
                        _ukernel_partial_simd!(
                            T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, g, gj, 1
                        )
                    else
                        _ukernel_packed_generic!(
                            T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, g, gj, 1
                        )
                    end
                else
                    if g >= gj + cols
                    elseif g + rows - 1 <= gj
                        if rows == MRv && cols == NRv && _use_simd(T)
                            _ukernel_full!(T, apptr, bpptr, cptr, ctx.ldc, kcp)
                        elseif _use_simd(T)
                            _ukernel_partial_simd!(
                                T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, g, gj, 0
                            )
                        else
                            _ukernel_packed_generic!(
                                T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, g, gj, 0
                            )
                        end
                    elseif _use_simd(T)
                        _ukernel_partial_simd!(
                            T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, g, gj, 2
                        )
                    else
                        _ukernel_packed_generic!(
                            T, apptr, bpptr, cptr, ctx.ldc, kcp, rows, cols, g, gj, 2
                        )
                    end
                end
                g += MRv
            end
            jr += NRv
        end
        gb += MCv
    end
    return nothing
end

function _gemm_packed_core_coop!(ctx::_GemmCtx{T}, nw::Int) where {T}
    cplx = _is_complex_fast(T)
    NCv = _nc(T)
    NRv = _nr(T)
    MRv = _mr(T)
    KCv = _kc(T)
    ku = _kunroll(T)
    panels = cld(ctx.m, MRv)
    bstride = _align_up(cld(NCv, nw), NRv)
    # `jc`/`pc` are bound fresh in each iteration (not reassigned) so the
    # worker closures capture plain values instead of `Core.Box`es.
    jc_next = 0
    while jc_next < ctx.n
        jc = jc_next
        nj = min(NCv, ctx.n - jc)
        pc_next = 0
        while pc_next < ctx.k
            pc = pc_next
            kc = min(KCv, ctx.k - pc)
            kcp = _align_up(kc, ku)
            _run_parallel_workers(
                nw,
                t -> begin
                    q = div(panels, nw)
                    r = rem(panels, nw)
                    startp = t * q + min(t, r)
                    np = q + (t < r ? 1 : 0)
                    if np > 0
                        row0 = startp * MRv
                        row1 = min(ctx.m, (startp + np) * MRv)
                        mca = row1 - row0
                        if mca > 0
                            if cplx
                                apR = _as_realptr(
                                    _real_type(T), _padd(ctx.ap, startp * MRv * kcp)
                                )
                                _pack_a_cplx!(
                                    T,
                                    apR,
                                    ctx.a,
                                    ctx.lda,
                                    row0,
                                    mca,
                                    pc,
                                    kc,
                                    ctx.alpha,
                                    kcp,
                                    ctx.asym,
                                    ctx.aherm,
                                    ctx.atr,
                                    ctx.acj,
                                    ctx.upper,
                                )
                            else
                                app = _padd(ctx.ap, startp * MRv * kcp)
                                if ctx.asym
                                    _pack_a_sym!(
                                        T,
                                        app,
                                        ctx.a,
                                        ctx.lda,
                                        row0,
                                        mca,
                                        pc,
                                        kc,
                                        ctx.alpha,
                                        kcp,
                                        ctx.upper,
                                        ctx.aherm,
                                    )
                                else
                                    _pack_a_general!(
                                        T,
                                        app,
                                        ctx.a,
                                        ctx.lda,
                                        row0,
                                        mca,
                                        pc,
                                        kc,
                                        ctx.alpha,
                                        kcp,
                                        ctx.atr,
                                        ctx.acj,
                                    )
                                end
                            end
                        end
                    end
                end,
            )
            _run_parallel_workers(
                nw,
                t -> begin
                    if ctx.mode == 0
                        c0 = div(nj * t, nw)
                        c1 = div(nj * (t + 1), nw)
                        if c0 < c1
                            if cplx
                                _gemm_coop_range_cplx!(
                                    T, ctx, t, nw, jc, c0, c1, bstride, pc, kc, kcp
                                )
                            else
                                _gemm_coop_range!(
                                    T, ctx, t, nw, jc, c0, c1, bstride, pc, kc, kcp
                                )
                            end
                        end
                    else
                        Tt = cld(nj, NRv)
                        npairs = cld(Tt, 2)
                        if npairs % nw == 0
                            q = div(npairs, nw)
                            pstart = t * q
                            lend = pstart + q
                            c0 = pstart * NRv
                            c1 = min(nj, lend * NRv)
                            if c0 < c1
                                if cplx
                                    _gemm_coop_range_cplx!(
                                        T, ctx, t, nw, jc, c0, c1, bstride, pc, kc, kcp
                                    )
                                else
                                    _gemm_coop_range!(
                                        T, ctx, t, nw, jc, c0, c1, bstride, pc, kc, kcp
                                    )
                                end
                            end
                            mstart = max(Tt > lend ? Tt - lend : 0, lend)
                            c0m = mstart * NRv
                            c1m = min(nj, (Tt - pstart) * NRv)
                            if c0m < c1m
                                if cplx
                                    _gemm_coop_range_cplx!(
                                        T,
                                        ctx,
                                        t,
                                        nw,
                                        jc,
                                        c0m,
                                        c1m,
                                        bstride,
                                        pc,
                                        kc,
                                        kcp,
                                    )
                                else
                                    _gemm_coop_range!(
                                        T,
                                        ctx,
                                        t,
                                        nw,
                                        jc,
                                        c0m,
                                        c1m,
                                        bstride,
                                        pc,
                                        kc,
                                        kcp,
                                    )
                                end
                            end
                        else
                            c0, c1 = _tri_worker_cols(ctx.mode, ctx.m, jc, nj, NRv, nw, t)
                            if c0 < c1
                                if cplx
                                    _gemm_coop_range_cplx!(
                                        T, ctx, t, nw, jc, c0, c1, bstride, pc, kc, kcp
                                    )
                                else
                                    _gemm_coop_range!(
                                        T, ctx, t, nw, jc, c0, c1, bstride, pc, kc, kcp
                                    )
                                end
                            end
                        end
                    end
                end,
            )
            pc_next += KCv
        end
        jc_next += NCv
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Low-latency worker dispatch
# ---------------------------------------------------------------------------
# Spawning `Threads.@spawn` tasks allocates a Task and wakes the scheduler on
# every call, which dominates small/medium GEMMs. On Julia 1.12, keep one
# sticky worker task waiting on each non-caller default thread, with a tiny
# per-worker atomic state machine. Idle workers spin briefly (with GC
# safepoints), then park on per-worker condition variables; a caller that
# happens to run off thread 1 or finds the pool busy falls back to spawned
# tasks.
#
# Worker states: the caller publishes a share by setting TASK; whoever runs it
# first claims it with a TASK -> RUN compare-and-swap (the worker, or the
# caller once its own share is done), and the runner stores SPIN when it
# finishes. Because the caller steals every share a worker has not claimed
# yet, it never waits on a thread that is busy with unrelated work, only on
# shares that are already running.

@inline function _pool_load_u32(p::Ptr{UInt32})
    Base.llvmcall(
        (
            """
    define i32 @entry(ptr %p) alwaysinline {
    top:
        %v = load atomic i32, ptr %p acquire, align 4
        ret i32 %v
    }
""",
            "entry",
        ), UInt32, Tuple{Ptr{UInt32}}, p
    )
end

@inline function _pool_store_u32!(p::Ptr{UInt32}, x::UInt32)
    Base.llvmcall(
        (
            """
    define void @entry(ptr %p, i32 %x) alwaysinline {
    top:
        store atomic i32 %x, ptr %p release, align 4
        ret void
    }
""",
            "entry",
        ),
        Cvoid,
        Tuple{Ptr{UInt32},UInt32},
        p,
        x,
    )
    return nothing
end

@inline function _pool_xchg_u32!(p::Ptr{UInt32}, x::UInt32)
    Base.llvmcall(
        (
            """
    define i32 @entry(ptr %p, i32 %x) alwaysinline {
    top:
        %v = atomicrmw xchg ptr %p, i32 %x acq_rel
        ret i32 %v
    }
""",
            "entry",
        ),
        UInt32,
        Tuple{Ptr{UInt32},UInt32},
        p,
        x,
    )
end

@inline function _pool_cas_u32!(p::Ptr{UInt32}, cmp::UInt32, new::UInt32)
    Base.llvmcall(
        (
            """
    define i8 @entry(ptr %p, i32 %c, i32 %n) alwaysinline {
    top:
        %r = cmpxchg ptr %p, i32 %c, i32 %n acq_rel acquire
        %ok = extractvalue { i32, i1 } %r, 1
        %b = zext i1 %ok to i8
        ret i8 %b
    }
""",
            "entry",
        ),
        Bool,
        Tuple{Ptr{UInt32},UInt32,UInt32},
        p,
        cmp,
        new,
    )
end

const _WS_TASK = UInt32(0)
const _WS_WAIT = UInt32(1)
const _WS_SPIN = UInt32(2)
const _WS_RUN = UInt32(3)
const _WS_STRIDE = 128
const _WS_MAX_SPIN = UInt32(1) << 18

const _WORKER_STATES = UInt64[]
const _WORKER_TASKS = Task[]
const _WORKER_CONDS = Threads.Condition[]
const _WORKER_JOB = Ref{Any}(nothing)
const _WORKER_ERR = Ref{Any}(nothing)
const _WORKER_BUSY = Threads.Atomic{Bool}(false)
const _WORKER_READY = Ref(false)
const _WORKER_NT = Ref(0)

@inline function _pool_ptr(k::Int)
    return reinterpret(Ptr{UInt32}, pointer(_WORKER_STATES) + k * _WS_STRIDE)
end

function _pool_worker_loop(k::Int)
    p = _pool_ptr(k)
    wait_counter = _WS_MAX_SPIN
    GC.@preserve _WORKER_STATES begin
        while true
            if _pool_load_u32(p) == _WS_TASK && _pool_cas_u32!(p, _WS_TASK, _WS_RUN)
                job = _WORKER_JOB[]
                try
                    Base.invokelatest(job, k)
                catch err
                    _WORKER_ERR[] = err
                finally
                    _pool_store_u32!(p, _WS_SPIN)
                end
                wait_counter = UInt32(0)
                continue
            end
            ccall(:jl_cpu_pause, Cvoid, ())
            Base.GC.safepoint()
            wait_counter += UInt32(1)
            if wait_counter > _WS_MAX_SPIN
                wait_counter = UInt32(0)
                if _pool_cas_u32!(p, _WS_SPIN, _WS_WAIT)
                    c = _WORKER_CONDS[k]
                    lock(c)
                    if _pool_load_u32(p) == _WS_WAIT
                        wait(c)
                    end
                    unlock(c)
                end
            end
        end
    end
    return nothing
end

@noinline function _pool_wake!(k::Int)
    c = _WORKER_CONDS[k]
    lock(c)
    notify(c)
    unlock(c)
    return nothing
end

# Builds the pool once, sized for the default thread count at first use. The
# state buffer is never resized afterwards (workers hold raw pointers into
# it); jobs wider than the pool use the spawned-task fallback.
function _pool_init!()
    nt = Threads.nthreads()
    nt >= 2 || return false
    resize!(_WORKER_TASKS, nt - 1)
    resize!(_WORKER_CONDS, nt - 1)
    resize!(_WORKER_STATES, nt * (_WS_STRIDE ÷ sizeof(UInt64)))
    fill!(_WORKER_STATES, 0)
    for k in 1:(nt - 1)
        _pool_store_u32!(_pool_ptr(k), _WS_SPIN)
        _WORKER_CONDS[k] = Threads.Condition()
        t = Task(() -> _pool_worker_loop(k))
        t.sticky = true
        ccall(:jl_set_task_tid, Cint, (Any, Cint), t, Cint(k))
        _WORKER_TASKS[k] = t
        @inbounds push!(Base.Workqueues[k + 1], t)
        ccall(:jl_wakeup_thread, Cvoid, (Int16,), Int16(k))
    end
    _WORKER_NT[] = nt
    _WORKER_READY[] = true
    return true
end

# Waits until no share in 1:(nw - 1) is published or running. Called with
# SIGINT deferred so an interrupt can never release the pool while a worker
# still runs a share of the current job.
function _pool_wait_idle(nw::Int)
    spins = 0
    while true
        done = true
        for k in 1:(nw - 1)
            st = _pool_load_u32(_pool_ptr(k))
            if st == _WS_TASK || st == _WS_RUN
                done = false
                break
            end
        end
        done && return nothing
        ccall(:jl_cpu_pause, Cvoid, ())
        spins += 1
        if spins & 1023 == 0
            Base.GC.safepoint()
            # Kernel shares never block, but a share that does (e.g. waits
            # on a timer serviced by this thread's event loop) must not
            # deadlock against this spin.
            spins >= (1 << 16) && (yield(); spins=0)
        end
    end
end

function _pool_try_run(nw::Int, f::F) where {F}
    @static if VERSION < v"1.13-"
        Threads.threadid() == 1 || return false
        # Deliberately conservative: only with exactly one interactive thread
        # (tid 0, the caller's) do the workers on tids 1..nt-1 leave the
        # interactive thread free and the caller off the default pool. With
        # no interactive thread the pinned spinning workers would occupy every
        # default thread and measured no faster than the spawned fallback.
        Threads.nthreads(:interactive) == 1 || return false
        Threads.atomic_cas!(_WORKER_BUSY, false, true) === false || return false
        try
            if !_WORKER_READY[]
                _pool_init!() || return false
            end
            nw <= _WORKER_NT[] || return false
            GC.@preserve _WORKER_STATES begin
                return Base.disable_sigint() do
                    _pool_dispatch!(nw, f)
                end
            end
        finally
            _WORKER_BUSY[] = false
        end
    else
        return false
    end
end

function _pool_dispatch!(nw::Int, f::F) where {F}
    # Defensive: never publish over a share that is still in flight.
    _pool_wait_idle(nw)
    _WORKER_ERR[] = nothing
    _WORKER_JOB[] = f
    for k in 1:(nw - 1)
        prev = _pool_xchg_u32!(_pool_ptr(k), _WS_TASK)
        if prev == _WS_WAIT
            _pool_wake!(k)
        end
    end
    main_err = nothing
    try
        f(0)
    catch err
        main_err = err
    end
    # Run every share no worker has claimed yet (e.g. its thread is busy
    # with unrelated work) on the caller instead of waiting for it.
    for k in 1:(nw - 1)
        pk = _pool_ptr(k)
        if _pool_load_u32(pk) == _WS_TASK && _pool_cas_u32!(pk, _WS_TASK, _WS_RUN)
            try
                f(k)
            catch err
                main_err === nothing && (main_err = err)
            finally
                _pool_store_u32!(pk, _WS_SPIN)
            end
        end
    end
    _pool_wait_idle(nw)
    err = _WORKER_ERR[]
    _WORKER_ERR[] = nothing
    _WORKER_JOB[] = nothing
    main_err === nothing || throw(main_err)
    err === nothing || throw(err)
    return true
end

# Short spin (in `jl_cpu_pause` iterations) for spawned fallback tasks before
# blocking in `wait`.
const _FALLBACK_SPIN = 1 << 14

# Run `f(0)` on the caller and `f(1), ..., f(nw-1)` on workers. Uses the
# persistent pool when available; otherwise spawns tasks, spins briefly on an
# atomic completion counter and then blocks on the tasks. Always waits for
# every share before returning or rethrowing.
function _run_parallel_workers(nw::Int, f::F) where {F}
    if nw <= 1
        f(0)
        return nothing
    end
    _pool_try_run(nw, f) && return nothing
    done = Threads.Atomic{Int}(0)
    tasks = Vector{Task}(undef, nw - 1)
    for t in 1:(nw - 1)
        let tt = t
            tasks[t] = Threads.@spawn begin
                try
                    f(tt)
                finally
                    Threads.atomic_add!(done, 1)
                end
            end
        end
    end
    main_err = nothing
    try
        f(0)
    catch err
        main_err = err
    end
    spins = 0
    while done[] < nw - 1 && spins < _FALLBACK_SPIN
        ccall(:jl_cpu_pause, Cvoid, ())
        spins += 1
    end
    task_err = nothing
    for t in 1:(nw - 1)
        try
            wait(tasks[t])
        catch err
            # Match the pool path, which rethrows the share's own exception.
            e = err isa TaskFailedException ? err.task.exception : err
            task_err === nothing && (task_err = e)
        end
    end
    main_err === nothing || throw(main_err)
    task_err === nothing || throw(task_err)
    return nothing
end

@inline function _thread_wake_work(::Type{T}) where {T}
    # Approximate work (measured GFLOP-equivalents) needed to amortize a
    # multi-thread wakeup for this element type.
    rate = if T === Float64
        70e9
    elseif T === Float32
        140e9
    elseif T === ComplexF64
        15e9
    elseif T === ComplexF32
        30e9
    else
        1e9
    end
    return 1e-5 * rate
end

@inline function _choose_workers(
    nt::Int, split_dim::Int, per_worker_wake::Float64, work::Float64, max_tiles::Int
)
    nw = min(nt, max(1, max_tiles))
    while nw > 1
        threshold = per_worker_wake * (nw / (nw - 1))
        work < threshold || break
        nw -= 1
    end
    return min(nw, max(1, split_dim))
end

function _gemm_packed_core_serpack!(ctx::_GemmCtx{T}, nw::Int) where {T}
    cplx = _is_complex_fast(T)
    NCv = _nc(T)
    MRv = _mr(T)
    KCv = _kc(T)
    ku = _kunroll(T)
    bstride = _align_up(cld(NCv, nw), _nr(T))
    # `jc`/`pc` are bound fresh in each iteration (not reassigned) so the
    # worker closures capture plain values instead of `Core.Box`es.
    jc_next = 0
    while jc_next < ctx.n
        jc = jc_next
        nj = min(NCv, ctx.n - jc)
        pc_next = 0
        while pc_next < ctx.k
            pc = pc_next
            kc = min(KCv, ctx.k - pc)
            kcp = _align_up(kc, ku)
            if cplx
                _pack_a_cplx!(
                    T,
                    _as_realptr(_real_type(T), ctx.ap),
                    ctx.a,
                    ctx.lda,
                    0,
                    ctx.m,
                    pc,
                    kc,
                    ctx.alpha,
                    kcp,
                    ctx.asym,
                    ctx.aherm,
                    ctx.atr,
                    ctx.acj,
                    ctx.upper,
                )
            elseif ctx.asym
                _pack_a_sym!(
                    T,
                    ctx.ap,
                    ctx.a,
                    ctx.lda,
                    0,
                    ctx.m,
                    pc,
                    kc,
                    ctx.alpha,
                    kcp,
                    ctx.upper,
                    ctx.aherm,
                )
            else
                _pack_a_general!(
                    T,
                    ctx.ap,
                    ctx.a,
                    ctx.lda,
                    0,
                    ctx.m,
                    pc,
                    kc,
                    ctx.alpha,
                    kcp,
                    ctx.atr,
                    ctx.acj,
                )
            end
            _run_parallel_workers(
                nw,
                t -> begin
                    c0 = div(nj * t, nw)
                    c1 = div(nj * (t + 1), nw)
                    if c0 < c1
                        if cplx
                            _gemm_coop_range_cplx!(
                                T, ctx, t, nw, jc, c0, c1, bstride, pc, kc, kcp
                            )
                        else
                            _gemm_coop_range!(T, ctx, t, nw, jc, c0, c1, bstride, pc, kc, kcp)
                        end
                    end
                end,
            )
            pc_next += KCv
        end
        jc_next += NCv
    end
    return nothing
end

# Worker grid for the packed-B/direct-A path over a block of `panels` NR
# column panels and `rowtiles` MR row tiles: `ncg` column groups of whole
# panels times `nrg` row groups. Wide blocks use `nw` column groups; narrow
# (tall-skinny) blocks pick the grid with the fewest tiles per worker whose
# per-worker B slots (`cld(panels, ncg)` panels each) fit `cap` panels. Each C
# element's arithmetic does not depend on the grid, so results are identical
# for every thread count.
@inline function _bpack_grid(nw::Int, panels::Int, rowtiles::Int, cap::Int)
    panels >= nw && return nw, 1
    p = max(panels, 1)
    # ncg == panels (one panel per column group) always fits: p*nrg <= nw <= cap.
    best = (p, min(nw ÷ p, max(rowtiles, 1)))
    bestcost = typemax(Int)
    for ncg in p:-1:1
        nrg = min(nw ÷ ncg, max(rowtiles, 1))
        per = cld(p, ncg)
        ncg * nrg * per <= cap || continue
        # Micro-tiles per worker, plus its `per` panels of (duplicated) B
        # packing, counted as about one tile each.
        cost = per * cld(rowtiles, nrg) + per
        if cost < bestcost
            bestcost = cost
            best = (ncg, nrg)
        end
    end
    return best
end

# Row unit of packed-B/direct-A row groups: AVX-512 kernels work in 8-row
# blocks, so group edges stay on them (only the last group has a partial
# block); otherwise MR rows.
@inline _bpack_row_unit(::Type{T}) where {T} = _HAS_AVX512[] ? lcm(_mr(T), 8) : _mr(T)

@inline function _bpack_ap(::Val{ATR}, ctx::_GemmCtx, row::Int, pc::Int) where {ATR}
    return ATR ? _padd(ctx.a, pc * ctx.lda + row) : _padd(ctx.a, row * ctx.lda + pc)
end

function _bpack_worker!(
    atrv::Val{ATR},
    ctx::_GemmCtx{T},
    worker::Int,
    nw::Int,
    jc::Int,
    nj::Int,
    pc::Int,
    kc::Int,
) where {ATR,T}
    T === Float64 || T === Float32 || return nothing
    NRv = _nr(T)
    MRv = _mr(T)
    MCv = _mc_bpack(T, ctx.m)
    RA = _bpack_row_unit(T)
    if ctx.mode == 0
        panels = cld(nj, NRv)
        # The B buffer holds at least _kc_bpack(T) * (_nc_bpack(T) + nw*NR)
        # elements (_b_need); `_bpack_grid` caps the total packed panels to fit.
        ncg, nrg = _bpack_grid(nw, panels, cld(ctx.m, RA), _nc_bpack(T) ÷ NRv + nw)
        worker < ncg * nrg || return nothing
        cg = worker % ncg
        rg = worker ÷ ncg
        # Whole NR panels per column group: only the last group has a short
        # panel, and no two groups write the same C columns.
        c0 = min(nj, div(panels * cg, ncg) * NRv)
        c1 = min(nj, div(panels * (cg + 1), ncg) * NRv)
        # Balanced row groups of whole RA-row tiles: `nrg <= rowtiles`, so every
        # group gets at least one tile.
        rowtiles = cld(ctx.m, RA)
        r0 = min(ctx.m, div(rowtiles * rg, nrg) * RA)
        r1 = min(ctx.m, div(rowtiles * (rg + 1), nrg) * RA)
        (c0 >= c1 || r0 >= r1) && return nothing
        bstride = cld(panels, ncg) * NRv
        # Each worker only stores `kc` rows of its packed panels, so workers can
        # be spaced by the actual panel depth instead of the maximum KB. This also
        # makes the per-worker TRSM update slots (sized in KCPT columns) fit.
        buf = _padd(ctx.bp, worker * kc * bstride)
        neg = ctx.alpha == -one(T)
        alpha = neg ? one(T) : ctx.alpha
        GC.@preserve ctx begin
            jr = 0
            pidx = 0
            while jr < c1 - c0
                w = min(NRv, c1 - c0 - jr)
                bp = _padd(buf, pidx * kc * NRv)
                _pack_b_general!(
                    T, bp, ctx.b, ctx.ldb, pc, kc, jc + c0 + jr, w, kc, ctx.btr, ctx.bcj
                )
                if neg
                    _negate_packed_panel!(T, bp, kc * NRv)
                end
                jr += w
                pidx += 1
            end
            gb = r0
            while gb < r1
                mc = min(MCv, r1 - gb)
                jr = 0
                pidx = 0
                while jr < c1 - c0
                    w = min(NRv, c1 - c0 - jr)
                    bp = _padd(buf, pidx * kc * NRv)
                    cp = _padd(ctx.c, gb * ctx.ldc + jc + c0 + jr)
                    ap = _bpack_ap(atrv, ctx, gb, pc)
                    _direct_gemm_bn!(
                        T, cp, ctx.ldc, ap, ctx.lda, bp, NRv, mc, w, kc, alpha, one(T), atrv
                    )
                    jr += w
                    pidx += 1
                end
                gb += mc
            end
        end
        return nothing
    end
    # Triangular output (SYRK/SYR2K mode 1 = lower, 2 = upper). Partition the
    # column panels by triangular tile weight (same split as the packed
    # kernels) so every worker gets comparable work. Each worker's packed
    # panels are stored at their own column offset (whole NR panels), so the
    # slots stay disjoint and fit the shared buffer.
    c0, c1 = _tri_worker_cols(ctx.mode, ctx.m, jc, nj, NRv, nw, worker)
    c0 >= c1 && return nothing
    r0 = 0
    r1 = ctx.m
    buf = _padd(ctx.bp, c0 * kc)
    neg = ctx.alpha == -one(T)
    alpha = neg ? one(T) : ctx.alpha
    # Only the diagonal panel band needs masking; everything strictly inside
    # the triangle uses the full direct kernel, and the complementary band is
    # skipped. The diagonal band is evaluated into a small tile with the same
    # kernel and added with a triangular mask, preserving the k-order.
    lower = ctx.mode == 1
    diag = Vector{T}(undef, NRv * NRv)
    GC.@preserve ctx diag begin
        dp = pointer(diag)
        jr = 0
        pidx = 0
        while jr < c1 - c0
            w = min(NRv, c1 - c0 - jr)
            bp = _padd(buf, pidx * kc * NRv)
            _pack_b_general!(
                T, bp, ctx.b, ctx.ldb, pc, kc, jc + c0 + jr, w, kc, ctx.btr, ctx.bcj
            )
            if neg
                _negate_packed_panel!(T, bp, kc * NRv)
            end
            col0 = jc + c0 + jr
            if lower
                # Full rows: g >= col0 + w - 1.
                g0 = max(r0, col0 + w - 1)
                gb = g0
                while gb < r1
                    mc = min(MCv, r1 - gb)
                    cp = _padd(ctx.c, gb * ctx.ldc + col0)
                    ap = _bpack_ap(atrv, ctx, gb, pc)
                    _direct_gemm_bn!(
                        T, cp, ctx.ldc, ap, ctx.lda, bp, NRv, mc, w, kc, alpha, one(T), atrv
                    )
                    gb += mc
                end
                # Diagonal band: col0 <= g < col0 + w - 1.
                d0 = max(r0, col0)
                d1 = min(r1, col0 + w - 1)
            else
                # Full rows: g <= col0 (upper triangle).
                g1 = min(r1, col0 + 1)
                gb = r0
                while gb < g1
                    mc = min(MCv, g1 - gb)
                    cp = _padd(ctx.c, gb * ctx.ldc + col0)
                    ap = _bpack_ap(atrv, ctx, gb, pc)
                    _direct_gemm_bn!(
                        T, cp, ctx.ldc, ap, ctx.lda, bp, NRv, mc, w, kc, alpha, one(T), atrv
                    )
                    gb += mc
                end
                # Diagonal band: col0 < g < col0 + w.
                d0 = max(r0, col0 + 1)
                d1 = min(r1, col0 + w)
            end
            if d0 < d1
                mc = d1 - d0
                ap = _bpack_ap(atrv, ctx, d0, pc)
                _direct_gemm_bn!(
                    T, dp, NRv, ap, ctx.lda, bp, NRv, mc, w, kc, alpha, zero(T), atrv
                )
                for r in 0:(mc - 1)
                    g = d0 + r
                    jlo = lower ? 0 : max(0, g - col0)
                    jhi = lower ? min(w, g - col0 + 1) : w
                    cp = _padd(ctx.c, g * ctx.ldc + col0)
                    trow = _padd(dp, r * NRv)
                    for j in jlo:(jhi - 1)
                        cptr = _padd(cp, j)
                        unsafe_store!(cptr, unsafe_load(cptr) + unsafe_load(trow, j + 1))
                    end
                end
            end
            jr += w
            pidx += 1
        end
    end
    return nothing
end

@inline function _bpack_run!(
    atrv::Val{ATR}, ctx::_GemmCtx{T}, nw::Int, jc::Int, nj::Int, pc::Int, kc::Int
) where {ATR,T}
    if nw <= 1
        _bpack_worker!(atrv, ctx, 0, 1, jc, nj, pc, kc)
    else
        _run_parallel_workers(nw, t -> _bpack_worker!(atrv, ctx, t, nw, jc, nj, pc, kc))
    end
    return nothing
end

function _gemm_bpack_direct_a!(ctx::_GemmCtx{T}, nt::Int) where {T}
    T === Float64 || T === Float32 || return nothing
    n = ctx.n
    NCv = _nc_bpack(T)
    NRv = _nr(T)
    KCv = _kc_bpack(T)
    work = (ctx.mode == 0 ? 1.0 : 0.5) * 2.0 * ctx.m * n * ctx.k
    # Fewer column panels than threads (tall-skinny C): the worker grid adds
    # row groups (see _bpack_grid) instead of idling threads.
    strips = max(1, cld(n, NRv))
    cap = strips >= nt ? nt : min(nt, strips * max(1, cld(ctx.m, _bpack_row_unit(T))))
    nw = _choose_workers(nt, cap, _thread_wake_work(T), work, cap)
    jc = 0
    blocks_left = cld(n, NCv)
    while jc < n
        rem = n - jc
        nj = blocks_left <= 1 ? rem : min(NCv, _align_up(cld(rem, blocks_left), NRv))
        pc = 0
        while pc < ctx.k
            kc = min(KCv, ctx.k - pc)
            _bpack_run!(Val(ctx.atr), ctx, nw, jc, nj, pc, kc)
            pc += KCv
        end
        jc += nj
        blocks_left -= 1
    end
    return nothing
end

function _gemm_packed_core!(ctx::_GemmCtx{T}, nt::Int, allow_bpack::Bool=true) where {T}
    if allow_bpack &&
        (T === Float64 || T === Float32) &&
        (ctx.mode == 0 || ctx.mode == 1 || ctx.mode == 2) &&
        !ctx.atr &&
        !ctx.acj &&
        !ctx.asym &&
        !ctx.aherm &&
        !ctx.bsym &&
        !ctx.bherm &&
        cld(ctx.n, _nr(T)) >= _BPACK_MIN_STRIPS
        _gemm_bpack_direct_a!(ctx, nt)
        return nothing
    end
    n = ctx.n
    # Not worth spawning tasks for small products (cf. Zig's MIN_PANEL).
    # Triangular modes (SYRK/HERK/...) compute half of C.
    if nt > 1 && widemul(ctx.m, n) * ctx.k ÷ (ctx.mode == 0 ? 1 : 2) < _MIN_THREAD_WORK
        nt = 1
    end
    if nt <= 1 || n <= 0
        _gemm_strip_worker!(T, ctx, 0, 1)
        return nothing
    end
    work = 2.0 * ctx.m * n * ctx.k
    if ctx.mode != 0
        work *= 0.5
    end
    nw = _choose_workers(nt, n, _thread_wake_work(T), work, min(max(1, cld(n, _nr(T))), nt))
    # Tall-skinny: too few column strips for `nt` workers, so split rows.
    if cld(n, _nr(T)) < nt && _gemm_row_split!(ctx, nt)
        return nothing
    end
    if nw <= 1
        _gemm_strip_worker!(T, ctx, 0, 1)
    else
        mround = _align_up(ctx.m, _mr(T))
        if (_use_simd(T) || _is_complex_fast(T)) && ctx.m > 0 && mround <= nt * _mc(T)
            if work >= 5.0e7 || ctx.mode != 0
                _gemm_packed_core_coop!(ctx, nw)
            else
                _gemm_packed_core_serpack!(ctx, nw)
            end
        else
            _run_parallel_workers(nw, t -> _gemm_strip_worker!(T, ctx, t, nw))
        end
    end
    return nothing
end

function _gemm_packed_core2!(ctx1::_GemmCtx{T}, ctx2::_GemmCtx{T}, nt::Int) where {T}
    n = ctx1.n
    if nt <= 1 || n <= 0
        _gemm_strip_worker!(T, ctx1, 0, 1)
        _gemm_strip_worker!(T, ctx2, 0, 1)
        return nothing
    end
    work = 2.0 * ctx1.m * n * ctx1.k
    if ctx1.mode != 0
        work *= 0.5
    end
    work *= 2.0
    nw = _choose_workers(nt, n, _thread_wake_work(T), work, min(max(1, cld(n, _nr(T))), nt))
    if nw <= 1
        _gemm_strip_worker!(T, ctx1, 0, 1)
        _gemm_strip_worker!(T, ctx2, 0, 1)
        return nothing
    end
    if (_use_simd(T) || _is_complex_fast(T)) &&
        ctx1.m > 0 &&
        ctx1.m == ctx2.m &&
        ctx1.n == ctx2.n &&
        ctx1.k == ctx2.k &&
        ctx1.mode == ctx2.mode &&
        ctx1.m * ctx1.k >= 131072 &&
        _align_up(ctx1.m, _mr(T)) <= nt * _mc(T)
        _gemm_packed_core_coop!(ctx1, nw)
        _gemm_packed_core_coop!(ctx2, nw)
        return nothing
    end
    _run_parallel_workers(nw, t -> begin
        _gemm_strip_worker!(T, ctx1, t, nw)
        _gemm_strip_worker!(T, ctx2, t, nw)
    end)
    return nothing
end

# Tall-skinny plain GEMM: too few column strips for `nt` workers, so split
# rows instead. Each task packs its own copy of the (narrow) B panel into a
# private slot. Triangular stores and symmetric A reads use absolute row
# indices, so only `mode == 0` without a symmetric A qualifies. Returns false
# (doing nothing) when the split does not apply.
function _gemm_row_split!(ctx::_GemmCtx{T}, nt::Int) where {T}
    (ctx.mode == 0 && !ctx.asym) || return false
    # Not worth spawning tasks for small products (cf. Zig's MIN_PANEL).
    widemul(ctx.m, ctx.n) * ctx.k >= _MIN_THREAD_WORK || return false
    MRv, NRv = _mr(T), _nr(T)
    want = min(nt, ctx.m ÷ MRv)
    want >= 2 || return false
    work = 2.0 * ctx.m * ctx.n * ctx.k
    nw = _choose_workers(nt, want, _thread_wake_work(T), work, want)
    nw >= 2 || return false
    rows = _align_up(cld(ctx.m, nw), MRv)
    nw = cld(ctx.m, rows)
    slot = _align_up(min(ctx.n, _nc(T)), NRv)
    # The packed-B buffer holds at least NC + 2*nt*NR columns (see _b_need).
    (nw >= 2 && nw * slot <= _nc(T) + 2 * nt * NRv) || return false
    KCPT = _kcp(T)
    MCv = _mc(T)
    _run_parallel_workers(
        nw,
        t -> begin
            r0 = t * rows
            mt = min(rows, ctx.m - r0)
            sub = _GemmCtx{T}(
                _padd(ctx.c, r0 * ctx.ldc),
                ctx.ldc,
                ctx.atr ? _padd(ctx.a, r0) : _padd(ctx.a, r0 * ctx.lda),
                ctx.lda,
                ctx.atr,
                ctx.acj,
                ctx.asym,
                ctx.aherm,
                ctx.b,
                ctx.ldb,
                ctx.btr,
                ctx.bcj,
                ctx.bsym,
                ctx.bherm,
                mt,
                ctx.n,
                ctx.k,
                ctx.alpha,
                ctx.mode,
                ctx.upper,
                _padd(ctx.ap, t * MCv * KCPT),
                _padd(ctx.bp, t * KCPT * slot),
            )
            _gemm_strip_worker!(T, sub, 0, 1)
        end,
    )
    return true
end

@inline function _trans_flags(tr::Int)
    return (tr != 0, tr == 2)
end

# Internal add-only rectangular GEMM used by TRMM/TRSM updates.
function _gemm_update!(
    ::Type{T},
    C::Ptr{T},
    ldc::Int,
    A::Ptr{T},
    lda::Int,
    atr::Bool,
    acj::Bool,
    B::Ptr{T},
    ldb::Int,
    btr::Bool,
    bcj::Bool,
    m::Int,
    n::Int,
    k::Int,
    alpha::T,
    ap::Ptr{T},
    bp::Ptr{T},
    nt::Int,
    bcols::Int=_nc(T),
) where {T}
    # `bp` only holds `bcols` packed columns (a per-task slot when the caller
    # is a threaded triangular worker), so update in column chunks that fit.
    step = min(_nc(T), bcols)
    j = 0
    while j < n
        nj = min(step, n - j)
        Bj = btr ? _padd(B, j * ldb) : _padd(B, j)
        ctx = _GemmCtx{T}(
            _padd(C, j),
            ldc,
            A,
            lda,
            atr,
            acj,
            false,
            false,
            Bj,
            ldb,
            btr,
            bcj,
            false,
            false,
            m,
            nj,
            k,
            alpha,
            0,
            false,
            ap,
            bp,
        )
        if (T === Float64 || T === Float32) && !atr && !acj && k <= _kcp(T)
            # Packed-B/direct-A updates avoid packing A. The guard keeps the
            # packed panels within a per-worker KCPT×bcols slot and selects
            # the same path for every thread partition (bitwise determinism).
            # Threaded triangular workers pass nt == 1, so one worker packs
            # kc * align_up(nj, NR) <= KCPT * bcols (bcols is a multiple of
            # NR); nt > 1 callers pass the whole `_b_need`-sized buffer.
            # Zig's `gemmUpdate` keeps the packed core, so Julia/Zig TRSM and
            # TRMM agree to rounding, not bitwise.
            _gemm_bpack_direct_a!(ctx, nt)
        else
            _gemm_packed_core!(ctx, nt, false)
        end
        j += nj
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Generic scalar fallbacks
# ---------------------------------------------------------------------------

@inline function _read_logical(
    A::AbstractVector, ld::Int, tr::Bool, cj::Bool, i::Int, q::Int
)
    v = tr ? A[q * ld + i + 1] : A[i * ld + q + 1]
    return cj ? _cj(v) : v
end

function _gemm_generic_rows!(
    ::Type{T},
    C::AbstractVector{T},
    ldc::Int,
    A::AbstractVector{T},
    lda::Int,
    B::AbstractVector{T},
    ldb::Int,
    m::Int,
    n::Int,
    k::Int,
    alpha::T,
    beta::T,
    atr::Bool,
    acj::Bool,
    btr::Bool,
    bcj::Bool,
    worker::Int,
    nworkers::Int,
) where {T}
    i = worker
    @inbounds while i < m
        for j in 0:(n - 1)
            s = zero(T)
            for q in 0:(k - 1)
                av = _read_logical(A, lda, atr, acj, i, q)
                bv = _read_logical(B, ldb, btr, bcj, q, j)
                s = _fmac(alpha * av, bv, s)
            end
            idx = i * ldc + j + 1
            C[idx] = iszero(beta) ? s : _fmac(beta, C[idx], s)
        end
        i += nworkers
    end
    return nothing
end

function _gemm_generic!(
    ::Type{T},
    C::AbstractVector{T},
    ldc::Int,
    A::AbstractVector{T},
    lda::Int,
    B::AbstractVector{T},
    ldb::Int,
    m::Int,
    n::Int,
    k::Int,
    alpha::T,
    beta::T,
    atr::Bool,
    acj::Bool,
    btr::Bool,
    bcj::Bool,
    nt::Int,
) where {T}
    (m == 0 || n == 0) && return nothing
    if k == 0 || iszero(alpha)
        @inbounds for i in 0:(m - 1), j in 0:(n - 1)
            idx = i * ldc + j + 1
            C[idx] = iszero(beta) ? zero(T) : beta * C[idx]
        end
        return nothing
    end
    nt = _threadsafe_writes(C) ? min(nt, m) : 1
    if nt <= 1
        _gemm_generic_rows!(
            T, C, ldc, A, lda, B, ldb, m, n, k, alpha, beta, atr, acj, btr, bcj, 0, 1
        )
    else
        @sync for t in 0:(nt - 1)
            Threads.@spawn _gemm_generic_rows!(
                T, C, ldc, A, lda, B, ldb, m, n, k, alpha, beta, atr, acj, btr, bcj, t, nt
            )
        end
    end
    return nothing
end

@inline function _sym_read_generic(
    A::AbstractVector, ld::Int, i::Int, j::Int, upper::Bool, herm::Bool
)
    if i == j
        v = A[i * ld + i + 1]
        return herm ? _project_real(v) : v
    end
    in_sel = upper ? (i < j) : (i > j)
    if in_sel
        return A[i * ld + j + 1]
    else
        v = A[j * ld + i + 1]
        return herm ? _cj(v) : v
    end
end

@inline function _tri_elem_generic(
    A::AbstractVector, ld::Int, i::Int, j::Int, tr::Bool, cj::Bool, unit::Bool
)
    if i == j
        unit && return one(eltype(A))
        v = A[i * ld + i + 1]
        return cj ? _cj(v) : v
    end
    v = tr ? A[j * ld + i + 1] : A[i * ld + j + 1]
    return cj ? _cj(v) : v
end

# Generic rank-k single product: product X*Yᵀ where logical X,Y are n×k with
# their own transpose/conj read flags.
function _rankk1_generic_rows!(
    ::Type{T},
    C::AbstractVector{T},
    ldc::Int,
    A::AbstractVector{T},
    lda::Int,
    atr::Bool,
    acj::Bool,
    B::AbstractVector{T},
    ldb::Int,
    ytr::Bool,
    ycj::Bool,
    n::Int,
    k::Int,
    alpha::T,
    beta::T,
    upper::Bool,
    worker::Int,
    nworkers::Int,
) where {T}
    i = worker
    @inbounds while i < n
        jr = upper ? (i:(n - 1)) : (0:i)
        for j in jr
            s = zero(T)
            for q in 0:(k - 1)
                xv = _read_logical(A, lda, atr, acj, i, q)
                yv = _read_logical(B, ldb, ytr, ycj, j, q)
                s = _fmac(alpha * xv, yv, s)
            end
            idx = i * ldc + j + 1
            C[idx] = iszero(beta) ? s : _fmac(beta, C[idx], s)
        end
        i += nworkers
    end
    return nothing
end

function _rankk1_generic!(
    ::Type{T},
    C::AbstractVector{T},
    ldc::Int,
    A::AbstractVector{T},
    lda::Int,
    atr::Bool,
    acj::Bool,
    B::AbstractVector{T},
    ldb::Int,
    ytr::Bool,
    ycj::Bool,
    n::Int,
    k::Int,
    alpha::T,
    beta::T,
    upper::Bool,
    nt::Int,
) where {T}
    n == 0 && return nothing
    nt = _threadsafe_writes(C) ? min(nt, n) : 1
    if nt <= 1
        _rankk1_generic_rows!(
            T, C, ldc, A, lda, atr, acj, B, ldb, ytr, ycj, n, k, alpha, beta, upper, 0, 1
        )
    else
        @sync for t in 0:(nt - 1)
            Threads.@spawn _rankk1_generic_rows!(
                T,
                C,
                ldc,
                A,
                lda,
                atr,
                acj,
                B,
                ldb,
                ytr,
                ycj,
                n,
                k,
                alpha,
                beta,
                upper,
                t,
                nt,
            )
        end
    end
    return nothing
end

function _rankk2_generic_rows!(
    ::Type{T},
    C::AbstractVector{T},
    ldc::Int,
    A1::AbstractVector{T},
    lda1::Int,
    a1tr::Bool,
    a1cj::Bool,
    B1::AbstractVector{T},
    ldb1::Int,
    b1tr::Bool,
    b1cj::Bool,
    A2::AbstractVector{T},
    lda2::Int,
    a2tr::Bool,
    a2cj::Bool,
    B2::AbstractVector{T},
    ldb2::Int,
    b2tr::Bool,
    b2cj::Bool,
    n::Int,
    k::Int,
    alpha::T,
    alpha2::T,
    beta_real::T,
    upper::Bool,
    worker::Int,
    nworkers::Int,
) where {T}
    i = worker
    @inbounds while i < n
        jr = upper ? (i:(n - 1)) : (0:i)
        for j in jr
            s1 = zero(T)
            s2 = zero(T)
            for q in 0:(k - 1)
                x1 = _read_logical(A1, lda1, a1tr, a1cj, i, q)
                y1 = _read_logical(B1, ldb1, b1tr, b1cj, j, q)
                x2 = _read_logical(A2, lda2, a2tr, a2cj, i, q)
                y2 = _read_logical(B2, ldb2, b2tr, b2cj, j, q)
                s1 = _fmac(alpha * x1, y1, s1)
                s2 = _fmac(alpha2 * x2, y2, s2)
            end
            idx = i * ldc + j + 1
            p = s1 + s2
            C[idx] = iszero(beta_real) ? p : _fmac(beta_real, C[idx], p)
        end
        i += nworkers
    end
    return nothing
end

function _rankk2_generic!(
    ::Type{T},
    C::AbstractVector{T},
    ldc::Int,
    A1::AbstractVector{T},
    lda1::Int,
    a1tr::Bool,
    a1cj::Bool,
    B1::AbstractVector{T},
    ldb1::Int,
    b1tr::Bool,
    b1cj::Bool,
    A2::AbstractVector{T},
    lda2::Int,
    a2tr::Bool,
    a2cj::Bool,
    B2::AbstractVector{T},
    ldb2::Int,
    b2tr::Bool,
    b2cj::Bool,
    n::Int,
    k::Int,
    alpha::T,
    alpha2::T,
    beta_real::T,
    upper::Bool,
    nt::Int,
) where {T}
    n == 0 && return nothing
    nt = _threadsafe_writes(C) ? min(nt, n) : 1
    if nt <= 1
        _rankk2_generic_rows!(
            T,
            C,
            ldc,
            A1,
            lda1,
            a1tr,
            a1cj,
            B1,
            ldb1,
            b1tr,
            b1cj,
            A2,
            lda2,
            a2tr,
            a2cj,
            B2,
            ldb2,
            b2tr,
            b2cj,
            n,
            k,
            alpha,
            alpha2,
            beta_real,
            upper,
            0,
            1,
        )
    else
        @sync for t in 0:(nt - 1)
            Threads.@spawn _rankk2_generic_rows!(
                T,
                C,
                ldc,
                A1,
                lda1,
                a1tr,
                a1cj,
                B1,
                ldb1,
                b1tr,
                b1cj,
                A2,
                lda2,
                a2tr,
                a2cj,
                B2,
                ldb2,
                b2tr,
                b2cj,
                n,
                k,
                alpha,
                alpha2,
                beta_real,
                upper,
                t,
                nt,
            )
        end
    end
    return nothing
end

function _symm_generic_rows!(
    ::Type{T},
    C::AbstractVector{T},
    ldc::Int,
    A::AbstractVector{T},
    lda::Int,
    B::AbstractVector{T},
    ldb::Int,
    m::Int,
    n::Int,
    alpha::T,
    beta::T,
    side_left::Bool,
    upper::Bool,
    herm::Bool,
    worker::Int,
    nworkers::Int,
    acj::Bool=false,
    btr::Bool=false,
    bcj::Bool=false,
) where {T}
    i = worker
    @inbounds while i < m
        for j in 0:(n - 1)
            s = zero(T)
            if side_left
                for q in 0:(m - 1)
                    av = _sym_read_generic(A, lda, i, q, upper, herm)
                    acj && (av = _cj(av))
                    s = _fmac(alpha * av, _read_logical(B, ldb, btr, bcj, q, j), s)
                end
            else
                for q in 0:(n - 1)
                    av = _sym_read_generic(A, lda, q, j, upper, herm)
                    acj && (av = _cj(av))
                    s = _fmac(alpha * _read_logical(B, ldb, btr, bcj, i, q), av, s)
                end
            end
            idx = i * ldc + j + 1
            C[idx] = iszero(beta) ? s : _fmac(beta, C[idx], s)
        end
        i += nworkers
    end
    return nothing
end

function _symm_generic!(
    ::Type{T},
    C::AbstractVector{T},
    ldc::Int,
    A::AbstractVector{T},
    lda::Int,
    B::AbstractVector{T},
    ldb::Int,
    m::Int,
    n::Int,
    alpha::T,
    beta::T,
    side_left::Bool,
    upper::Bool,
    herm::Bool,
    nt::Int,
    acj::Bool=false,
    btr::Bool=false,
    bcj::Bool=false,
) where {T}
    (m == 0 || n == 0) && return nothing
    kk = side_left ? m : n
    if kk == 0 || iszero(alpha)
        @inbounds for i in 0:(m - 1), j in 0:(n - 1)
            idx = i * ldc + j + 1
            C[idx] = iszero(beta) ? zero(T) : beta * C[idx]
        end
        return nothing
    end
    nt = _threadsafe_writes(C) ? min(nt, m) : 1
    if nt <= 1
        _symm_generic_rows!(
            T,
            C,
            ldc,
            A,
            lda,
            B,
            ldb,
            m,
            n,
            alpha,
            beta,
            side_left,
            upper,
            herm,
            0,
            1,
            acj,
            btr,
            bcj,
        )
    else
        @sync for t in 0:(nt - 1)
            Threads.@spawn _symm_generic_rows!(
                T,
                C,
                ldc,
                A,
                lda,
                B,
                ldb,
                m,
                n,
                alpha,
                beta,
                side_left,
                upper,
                herm,
                t,
                nt,
                acj,
                btr,
                bcj,
            )
        end
    end
    return nothing
end

function _trsm_generic!(
    ::Type{T},
    A::AbstractVector{T},
    lda::Int,
    X::AbstractVector{T},
    ldx::Int,
    m::Int,
    n::Int,
    alpha::T,
    side_left::Bool,
    upper::Bool,
    tr::Bool,
    cj::Bool,
    unit::Bool,
) where {T}
    (m == 0 || n == 0) && return nothing
    if iszero(alpha)
        @inbounds for i in 0:(m - 1), c in 0:(n - 1)
            X[i * ldx + c + 1] = zero(T)
        end
        return nothing
    end
    if alpha != one(T)
        @inbounds for i in 0:(m - 1), c in 0:(n - 1)
            X[i * ldx + c + 1] *= alpha
        end
    end
    @inbounds if side_left
        if !upper
            for i in 0:(m - 1)
                for c in 0:(n - 1)
                    s = X[i * ldx + c + 1]
                    for j in 0:(i - 1)
                        t = _tri_elem_generic(A, lda, i, j, tr, cj, unit)
                        s -= t * X[j * ldx + c + 1]
                    end
                    if !unit
                        d = _tri_elem_generic(A, lda, i, i, tr, cj, false)
                        s /= d
                    end
                    X[i * ldx + c + 1] = s
                end
            end
        else
            for i in (m - 1):-1:0
                for c in 0:(n - 1)
                    s = X[i * ldx + c + 1]
                    for j in (i + 1):(m - 1)
                        t = _tri_elem_generic(A, lda, i, j, tr, cj, unit)
                        s -= t * X[j * ldx + c + 1]
                    end
                    if !unit
                        d = _tri_elem_generic(A, lda, i, i, tr, cj, false)
                        s /= d
                    end
                    X[i * ldx + c + 1] = s
                end
            end
        end
    else
        if !upper
            for c in (n - 1):-1:0
                for r in 0:(m - 1)
                    s = X[r * ldx + c + 1]
                    for q in (c + 1):(n - 1)
                        t = _tri_elem_generic(A, lda, q, c, tr, cj, unit)
                        s -= X[r * ldx + q + 1] * t
                    end
                    if !unit
                        d = _tri_elem_generic(A, lda, c, c, tr, cj, false)
                        s /= d
                    end
                    X[r * ldx + c + 1] = s
                end
            end
        else
            for c in 0:(n - 1)
                for r in 0:(m - 1)
                    s = X[r * ldx + c + 1]
                    for q in 0:(c - 1)
                        t = _tri_elem_generic(A, lda, q, c, tr, cj, unit)
                        s -= X[r * ldx + q + 1] * t
                    end
                    if !unit
                        d = _tri_elem_generic(A, lda, c, c, tr, cj, false)
                        s /= d
                    end
                    X[r * ldx + c + 1] = s
                end
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Packed triangle/TRMM/TRSM helpers
# ---------------------------------------------------------------------------

@inline function _tri_elem_ptr(
    ::Type{T}, A::Ptr{T}, lda::Int, i::Int, j::Int, tr::Bool, cj::Bool, unit::Bool
) where {T}
    if i == j
        unit && return one(T)
        v = unsafe_load(_padd(A, i * lda + i))
        return cj ? _cj(v) : v
    end
    v = tr ? unsafe_load(_padd(A, j * lda + i)) : unsafe_load(_padd(A, i * lda + j))
    return cj ? _cj(v) : v
end

# Descriptor for a block of op(A) used as the LEFT operand of a GEMM update.
@inline function _tri_block_left(
    ::Type{T}, A::Ptr{T}, lda::Int, r0::Int, c0::Int, tr::Bool, cj::Bool
) where {T}
    if !tr
        return (_padd(A, r0 * lda + c0), false, cj)
    else
        return (_padd(A, c0 * lda + r0), true, cj)
    end
end

# Descriptor for a block of op(A) used as the RIGHT operand of a GEMM update.
@inline function _tri_block_right(
    ::Type{T}, A::Ptr{T}, lda::Int, r0::Int, c0::Int, tr::Bool, cj::Bool
) where {T}
    if !tr
        return (_padd(A, r0 * lda + c0), false, cj)
    else
        return (_padd(A, c0 * lda + r0), true, cj)
    end
end

@inline function _row_scale_add!(
    ::Type{T}, dst::Ptr{T}, src::Ptr{T}, a::T, n::Int
) where {T}
    if _use_simd(T)
        VW = _vw(T)
        j = 0
        while j + VW <= n
            dv = _vload(Val(VW), _padd(dst, j))
            sv = _vload(Val(VW), _padd(src, j))
            _vstore!(Val(VW), _padd(dst, j), _vmuladd(a, sv, dv))
            j += VW
        end
        while j < n
            dv = unsafe_load(dst, j + 1)
            unsafe_store!(dst, _fmac(a, unsafe_load(src, j + 1), dv), j + 1)
            j += 1
        end
    else
        @inbounds for j in 0:(n - 1)
            dv = unsafe_load(dst, j + 1)
            unsafe_store!(dst, _fmac(a, unsafe_load(src, j + 1), dv), j + 1)
        end
    end
    return nothing
end

@inline function _row_scale_sub!(
    ::Type{T}, dst::Ptr{T}, src::Ptr{T}, a::T, n::Int
) where {T}
    if _use_simd(T)
        VW = _vw(T)
        j = 0
        while j + VW <= n
            dv = _vload(Val(VW), _padd(dst, j))
            sv = _vload(Val(VW), _padd(src, j))
            _vstore!(Val(VW), _padd(dst, j), _vmuladd(-a, sv, dv))
            j += VW
        end
        while j < n
            dv = unsafe_load(dst, j + 1)
            unsafe_store!(dst, muladd(-a, unsafe_load(src, j + 1), dv), j + 1)
            j += 1
        end
    else
        @inbounds for j in 0:(n - 1)
            dv = unsafe_load(dst, j + 1)
            unsafe_store!(dst, dv - a * unsafe_load(src, j + 1), j + 1)
        end
    end
    return nothing
end

@inline function _row_scale!(::Type{T}, dst::Ptr{T}, a::T, n::Int) where {T}
    if _use_simd(T)
        VW = _vw(T)
        j = 0
        while j + VW <= n
            dv = _vload(Val(VW), _padd(dst, j))
            _vstore!(Val(VW), _padd(dst, j), _vscale(a, dv))
            j += VW
        end
        while j < n
            unsafe_store!(dst, a * unsafe_load(dst, j + 1), j + 1)
            j += 1
        end
    else
        @inbounds for j in 0:(n - 1)
            unsafe_store!(dst, a * unsafe_load(dst, j + 1), j + 1)
        end
    end
    return nothing
end

@inline function _row_div!(::Type{T}, dst::Ptr{T}, d::T, n::Int) where {T}
    if _use_simd(T)
        VW = _vw(T)
        j = 0
        while j + VW <= n
            dv = _vload(Val(VW), _padd(dst, j))
            _vstore!(Val(VW), _padd(dst, j), _vdiv(dv, d))
            j += VW
        end
        while j < n
            unsafe_store!(dst, unsafe_load(dst, j + 1) / d, j + 1)
            j += 1
        end
    else
        @inbounds for j in 0:(n - 1)
            unsafe_store!(dst, unsafe_load(dst, j + 1) / d, j + 1)
        end
    end
    return nothing
end

@inline function _trmm_left_diag_f64_chunk!(
    A::Ptr{Float64},
    lda::Int,
    B::Ptr{Float64},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
)
    if !upper
        i = jb - 1
        while i >= 0
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(4), _padd(brow, 0))
            a1 = _vload(Val(4), _padd(brow, 4))
            a2 = _vload(Val(4), _padd(brow, 8))
            a3 = _vload(Val(4), _padd(brow, 12))
            a4 = _vload(Val(4), _padd(brow, 16))
            a5 = _vload(Val(4), _padd(brow, 20))
            a6 = _vload(Val(4), _padd(brow, 24))
            a7 = _vload(Val(4), _padd(brow, 28))
            if !unit
                d = _tri_elem_ptr(Float64, A, lda, r, r, tr, cj, false)
                a0 = _vscale(d, a0)
                a1 = _vscale(d, a1)
                a2 = _vscale(d, a2)
                a3 = _vscale(d, a3)
                a4 = _vscale(d, a4)
                a5 = _vscale(d, a5)
                a6 = _vscale(d, a6)
                a7 = _vscale(d, a7)
            end
            q = 0
            while q < i
                coeff = _tri_elem_ptr(Float64, A, lda, r, r0 + q, tr, cj, unit)
                rowq = _padd(B, (r0 + q) * ldb + c0)
                a0 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 0)), a0)
                a1 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 4)), a1)
                a2 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 8)), a2)
                a3 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 12)), a3)
                a4 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 16)), a4)
                a5 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 20)), a5)
                a6 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 24)), a6)
                a7 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 28)), a7)
                q += 1
            end
            _vstore!(Val(4), _padd(brow, 0), a0)
            _vstore!(Val(4), _padd(brow, 4), a1)
            _vstore!(Val(4), _padd(brow, 8), a2)
            _vstore!(Val(4), _padd(brow, 12), a3)
            _vstore!(Val(4), _padd(brow, 16), a4)
            _vstore!(Val(4), _padd(brow, 20), a5)
            _vstore!(Val(4), _padd(brow, 24), a6)
            _vstore!(Val(4), _padd(brow, 28), a7)
            i -= 1
        end
    else
        i = 0
        while i < jb
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(4), _padd(brow, 0))
            a1 = _vload(Val(4), _padd(brow, 4))
            a2 = _vload(Val(4), _padd(brow, 8))
            a3 = _vload(Val(4), _padd(brow, 12))
            a4 = _vload(Val(4), _padd(brow, 16))
            a5 = _vload(Val(4), _padd(brow, 20))
            a6 = _vload(Val(4), _padd(brow, 24))
            a7 = _vload(Val(4), _padd(brow, 28))
            if !unit
                d = _tri_elem_ptr(Float64, A, lda, r, r, tr, cj, false)
                a0 = _vscale(d, a0)
                a1 = _vscale(d, a1)
                a2 = _vscale(d, a2)
                a3 = _vscale(d, a3)
                a4 = _vscale(d, a4)
                a5 = _vscale(d, a5)
                a6 = _vscale(d, a6)
                a7 = _vscale(d, a7)
            end
            q = i + 1
            while q < jb
                coeff = _tri_elem_ptr(Float64, A, lda, r, r0 + q, tr, cj, unit)
                rowq = _padd(B, (r0 + q) * ldb + c0)
                a0 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 0)), a0)
                a1 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 4)), a1)
                a2 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 8)), a2)
                a3 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 12)), a3)
                a4 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 16)), a4)
                a5 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 20)), a5)
                a6 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 24)), a6)
                a7 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 28)), a7)
                q += 1
            end
            _vstore!(Val(4), _padd(brow, 0), a0)
            _vstore!(Val(4), _padd(brow, 4), a1)
            _vstore!(Val(4), _padd(brow, 8), a2)
            _vstore!(Val(4), _padd(brow, 12), a3)
            _vstore!(Val(4), _padd(brow, 16), a4)
            _vstore!(Val(4), _padd(brow, 20), a5)
            _vstore!(Val(4), _padd(brow, 24), a6)
            _vstore!(Val(4), _padd(brow, 28), a7)
            i += 1
        end
    end
    return nothing
end

@inline function _trmm_left_diag_f32_chunk!(
    A::Ptr{Float32},
    lda::Int,
    B::Ptr{Float32},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
)
    if !upper
        i = jb - 1
        while i >= 0
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(8), _padd(brow, 0))
            a1 = _vload(Val(8), _padd(brow, 8))
            a2 = _vload(Val(8), _padd(brow, 16))
            a3 = _vload(Val(8), _padd(brow, 24))
            a4 = _vload(Val(8), _padd(brow, 32))
            a5 = _vload(Val(8), _padd(brow, 40))
            a6 = _vload(Val(8), _padd(brow, 48))
            a7 = _vload(Val(8), _padd(brow, 56))
            if !unit
                d = _tri_elem_ptr(Float32, A, lda, r, r, tr, cj, false)
                a0 = _vscale(d, a0)
                a1 = _vscale(d, a1)
                a2 = _vscale(d, a2)
                a3 = _vscale(d, a3)
                a4 = _vscale(d, a4)
                a5 = _vscale(d, a5)
                a6 = _vscale(d, a6)
                a7 = _vscale(d, a7)
            end
            q = 0
            while q < i
                coeff = _tri_elem_ptr(Float32, A, lda, r, r0 + q, tr, cj, unit)
                rowq = _padd(B, (r0 + q) * ldb + c0)
                a0 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 0)), a0)
                a1 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 8)), a1)
                a2 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 16)), a2)
                a3 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 24)), a3)
                a4 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 32)), a4)
                a5 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 40)), a5)
                a6 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 48)), a6)
                a7 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 56)), a7)
                q += 1
            end
            _vstore!(Val(8), _padd(brow, 0), a0)
            _vstore!(Val(8), _padd(brow, 8), a1)
            _vstore!(Val(8), _padd(brow, 16), a2)
            _vstore!(Val(8), _padd(brow, 24), a3)
            _vstore!(Val(8), _padd(brow, 32), a4)
            _vstore!(Val(8), _padd(brow, 40), a5)
            _vstore!(Val(8), _padd(brow, 48), a6)
            _vstore!(Val(8), _padd(brow, 56), a7)
            i -= 1
        end
    else
        i = 0
        while i < jb
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(8), _padd(brow, 0))
            a1 = _vload(Val(8), _padd(brow, 8))
            a2 = _vload(Val(8), _padd(brow, 16))
            a3 = _vload(Val(8), _padd(brow, 24))
            a4 = _vload(Val(8), _padd(brow, 32))
            a5 = _vload(Val(8), _padd(brow, 40))
            a6 = _vload(Val(8), _padd(brow, 48))
            a7 = _vload(Val(8), _padd(brow, 56))
            if !unit
                d = _tri_elem_ptr(Float32, A, lda, r, r, tr, cj, false)
                a0 = _vscale(d, a0)
                a1 = _vscale(d, a1)
                a2 = _vscale(d, a2)
                a3 = _vscale(d, a3)
                a4 = _vscale(d, a4)
                a5 = _vscale(d, a5)
                a6 = _vscale(d, a6)
                a7 = _vscale(d, a7)
            end
            q = i + 1
            while q < jb
                coeff = _tri_elem_ptr(Float32, A, lda, r, r0 + q, tr, cj, unit)
                rowq = _padd(B, (r0 + q) * ldb + c0)
                a0 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 0)), a0)
                a1 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 8)), a1)
                a2 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 16)), a2)
                a3 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 24)), a3)
                a4 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 32)), a4)
                a5 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 40)), a5)
                a6 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 48)), a6)
                a7 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 56)), a7)
                q += 1
            end
            _vstore!(Val(8), _padd(brow, 0), a0)
            _vstore!(Val(8), _padd(brow, 8), a1)
            _vstore!(Val(8), _padd(brow, 16), a2)
            _vstore!(Val(8), _padd(brow, 24), a3)
            _vstore!(Val(8), _padd(brow, 32), a4)
            _vstore!(Val(8), _padd(brow, 40), a5)
            _vstore!(Val(8), _padd(brow, 48), a6)
            _vstore!(Val(8), _padd(brow, 56), a7)
            i += 1
        end
    end
    return nothing
end

@inline function _trmm_left_diag_cplx_f64_chunk!(
    ::Type{ComplexF64},
    A::Ptr{ComplexF64},
    lda::Int,
    B::Ptr{ComplexF64},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF64},
)
    R = _real_type(ComplexF64)
    CB = 16
    VW = 4
    srp = _as_realptr(R, scratch)
    sip = _padd(srp, jb * CB)
    i = 0
    while i < jb
        i2 = i
        src = _padd(B, (r0 + i) * ldb + c0)
        sre = _padd(srp, i * 16)
        sim = _padd(sip, i * 16)
        for u in 0:(CB ÷ VW - 1)
            _split_cplx4!(_padd(sre, u * 4), _padd(sim, u * 4), _padd(src, u * 4))
        end
        i += 1
    end
    if !upper
        i = jb - 1
        while i >= 0
            r = r0 + i
            ar0 = _v4load(_padd(srp, i * 16 + 0))
            ar1 = _v4load(_padd(srp, i * 16 + 4))
            ar2 = _v4load(_padd(srp, i * 16 + 8))
            ar3 = _v4load(_padd(srp, i * 16 + 12))
            ai0 = _v4load(_padd(sip, i * 16 + 0))
            ai1 = _v4load(_padd(sip, i * 16 + 4))
            ai2 = _v4load(_padd(sip, i * 16 + 8))
            ai3 = _v4load(_padd(sip, i * 16 + 12))
            if !unit
                d = _tri_elem_ptr(ComplexF64, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                drv = _v4splat(dr)
                div = _v4splat(di)
                nre0 = _v4sub(_v4mul(drv, ar0), _v4mul(div, ai0))
                nim0 = _v4add(_v4mul(div, ar0), _v4mul(drv, ai0))
                nre1 = _v4sub(_v4mul(drv, ar1), _v4mul(div, ai1))
                nim1 = _v4add(_v4mul(div, ar1), _v4mul(drv, ai1))
                nre2 = _v4sub(_v4mul(drv, ar2), _v4mul(div, ai2))
                nim2 = _v4add(_v4mul(div, ar2), _v4mul(drv, ai2))
                nre3 = _v4sub(_v4mul(drv, ar3), _v4mul(div, ai3))
                nim3 = _v4add(_v4mul(div, ar3), _v4mul(drv, ai3))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
                ar2 = nre2
                ai2 = nim2
                ar3 = nre3
                ai3 = nim3
            end
            q = 0
            while q < i
                coeff = _tri_elem_ptr(ComplexF64, A, lda, r, r0 + q, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                crv = _v4splat(cr)
                civ = _v4splat(ci)
                ncrv = _v4splat(-cr)
                nciv = _v4splat(-ci)
                xr0 = _v4load(_padd(srp, q * 16 + 0))
                xi0 = _v4load(_padd(sip, q * 16 + 0))
                xr1 = _v4load(_padd(srp, q * 16 + 4))
                xi1 = _v4load(_padd(sip, q * 16 + 4))
                xr2 = _v4load(_padd(srp, q * 16 + 8))
                xi2 = _v4load(_padd(sip, q * 16 + 8))
                xr3 = _v4load(_padd(srp, q * 16 + 12))
                xi3 = _v4load(_padd(sip, q * 16 + 12))
                ar0 = _v4fmadd(crv, xr0, ar0)
                ar0 = _v4fmadd(nciv, xi0, ar0)
                ai0 = _v4fmadd(crv, xi0, ai0)
                ai0 = _v4fmadd(civ, xr0, ai0)
                ar1 = _v4fmadd(crv, xr1, ar1)
                ar1 = _v4fmadd(nciv, xi1, ar1)
                ai1 = _v4fmadd(crv, xi1, ai1)
                ai1 = _v4fmadd(civ, xr1, ai1)
                ar2 = _v4fmadd(crv, xr2, ar2)
                ar2 = _v4fmadd(nciv, xi2, ar2)
                ai2 = _v4fmadd(crv, xi2, ai2)
                ai2 = _v4fmadd(civ, xr2, ai2)
                ar3 = _v4fmadd(crv, xr3, ar3)
                ar3 = _v4fmadd(nciv, xi3, ar3)
                ai3 = _v4fmadd(crv, xi3, ai3)
                ai3 = _v4fmadd(civ, xr3, ai3)
                q += 1
            end
            _v4store!(_padd(srp, i * 16 + 0), ar0)
            _v4store!(_padd(srp, i * 16 + 4), ar1)
            _v4store!(_padd(srp, i * 16 + 8), ar2)
            _v4store!(_padd(srp, i * 16 + 12), ar3)
            _v4store!(_padd(sip, i * 16 + 0), ai0)
            _v4store!(_padd(sip, i * 16 + 4), ai1)
            _v4store!(_padd(sip, i * 16 + 8), ai2)
            _v4store!(_padd(sip, i * 16 + 12), ai3)
            i -= 1
        end
    else
        i = 0
        while i < jb
            r = r0 + i
            ar0 = _v4load(_padd(srp, i * 16 + 0))
            ar1 = _v4load(_padd(srp, i * 16 + 4))
            ar2 = _v4load(_padd(srp, i * 16 + 8))
            ar3 = _v4load(_padd(srp, i * 16 + 12))
            ai0 = _v4load(_padd(sip, i * 16 + 0))
            ai1 = _v4load(_padd(sip, i * 16 + 4))
            ai2 = _v4load(_padd(sip, i * 16 + 8))
            ai3 = _v4load(_padd(sip, i * 16 + 12))
            if !unit
                d = _tri_elem_ptr(ComplexF64, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                drv = _v4splat(dr)
                div = _v4splat(di)
                nre0 = _v4sub(_v4mul(drv, ar0), _v4mul(div, ai0))
                nim0 = _v4add(_v4mul(div, ar0), _v4mul(drv, ai0))
                nre1 = _v4sub(_v4mul(drv, ar1), _v4mul(div, ai1))
                nim1 = _v4add(_v4mul(div, ar1), _v4mul(drv, ai1))
                nre2 = _v4sub(_v4mul(drv, ar2), _v4mul(div, ai2))
                nim2 = _v4add(_v4mul(div, ar2), _v4mul(drv, ai2))
                nre3 = _v4sub(_v4mul(drv, ar3), _v4mul(div, ai3))
                nim3 = _v4add(_v4mul(div, ar3), _v4mul(drv, ai3))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
                ar2 = nre2
                ai2 = nim2
                ar3 = nre3
                ai3 = nim3
            end
            q = i + 1
            while q < jb
                coeff = _tri_elem_ptr(ComplexF64, A, lda, r, r0 + q, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                crv = _v4splat(cr)
                civ = _v4splat(ci)
                ncrv = _v4splat(-cr)
                nciv = _v4splat(-ci)
                xr0 = _v4load(_padd(srp, q * 16 + 0))
                xi0 = _v4load(_padd(sip, q * 16 + 0))
                xr1 = _v4load(_padd(srp, q * 16 + 4))
                xi1 = _v4load(_padd(sip, q * 16 + 4))
                xr2 = _v4load(_padd(srp, q * 16 + 8))
                xi2 = _v4load(_padd(sip, q * 16 + 8))
                xr3 = _v4load(_padd(srp, q * 16 + 12))
                xi3 = _v4load(_padd(sip, q * 16 + 12))
                ar0 = _v4fmadd(crv, xr0, ar0)
                ar0 = _v4fmadd(nciv, xi0, ar0)
                ai0 = _v4fmadd(crv, xi0, ai0)
                ai0 = _v4fmadd(civ, xr0, ai0)
                ar1 = _v4fmadd(crv, xr1, ar1)
                ar1 = _v4fmadd(nciv, xi1, ar1)
                ai1 = _v4fmadd(crv, xi1, ai1)
                ai1 = _v4fmadd(civ, xr1, ai1)
                ar2 = _v4fmadd(crv, xr2, ar2)
                ar2 = _v4fmadd(nciv, xi2, ar2)
                ai2 = _v4fmadd(crv, xi2, ai2)
                ai2 = _v4fmadd(civ, xr2, ai2)
                ar3 = _v4fmadd(crv, xr3, ar3)
                ar3 = _v4fmadd(nciv, xi3, ar3)
                ai3 = _v4fmadd(crv, xi3, ai3)
                ai3 = _v4fmadd(civ, xr3, ai3)
                q += 1
            end
            _v4store!(_padd(srp, i * 16 + 0), ar0)
            _v4store!(_padd(srp, i * 16 + 4), ar1)
            _v4store!(_padd(srp, i * 16 + 8), ar2)
            _v4store!(_padd(srp, i * 16 + 12), ar3)
            _v4store!(_padd(sip, i * 16 + 0), ai0)
            _v4store!(_padd(sip, i * 16 + 4), ai1)
            _v4store!(_padd(sip, i * 16 + 8), ai2)
            _v4store!(_padd(sip, i * 16 + 12), ai3)
            i += 1
        end
    end
    i = 0
    while i < jb
        i2 = i
        dst = _padd(B, (r0 + i) * ldb + c0)
        for l in 0:(16 - 1)
            re = unsafe_load(srp, i * 16 + l + 1)
            im = unsafe_load(sip, i * 16 + l + 1)
            unsafe_store!(dst, ComplexF64(re, im), l + 1)
        end
        i += 1
    end
    return nothing
end

@inline function _trmm_left_diag_cplx_f32_chunk!(
    ::Type{ComplexF32},
    A::Ptr{ComplexF32},
    lda::Int,
    B::Ptr{ComplexF32},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF32},
)
    R = _real_type(ComplexF32)
    CB = 32
    VW = 8
    srp = _as_realptr(R, scratch)
    sip = _padd(srp, jb * CB)
    i = 0
    while i < jb
        i2 = i
        src = _padd(B, (r0 + i) * ldb + c0)
        sre = _padd(srp, i * 32)
        sim = _padd(sip, i * 32)
        for u in 0:(CB ÷ VW - 1)
            _split_cplx8!(_padd(sre, u * 8), _padd(sim, u * 8), _padd(src, u * 8))
        end
        i += 1
    end
    if !upper
        i = jb - 1
        while i >= 0
            r = r0 + i
            ar0 = _v8load(_padd(srp, i * 32 + 0))
            ar1 = _v8load(_padd(srp, i * 32 + 8))
            ar2 = _v8load(_padd(srp, i * 32 + 16))
            ar3 = _v8load(_padd(srp, i * 32 + 24))
            ai0 = _v8load(_padd(sip, i * 32 + 0))
            ai1 = _v8load(_padd(sip, i * 32 + 8))
            ai2 = _v8load(_padd(sip, i * 32 + 16))
            ai3 = _v8load(_padd(sip, i * 32 + 24))
            if !unit
                d = _tri_elem_ptr(ComplexF32, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                drv = _v8splat(dr)
                div = _v8splat(di)
                nre0 = _v8sub(_v8mul(drv, ar0), _v8mul(div, ai0))
                nim0 = _v8add(_v8mul(div, ar0), _v8mul(drv, ai0))
                nre1 = _v8sub(_v8mul(drv, ar1), _v8mul(div, ai1))
                nim1 = _v8add(_v8mul(div, ar1), _v8mul(drv, ai1))
                nre2 = _v8sub(_v8mul(drv, ar2), _v8mul(div, ai2))
                nim2 = _v8add(_v8mul(div, ar2), _v8mul(drv, ai2))
                nre3 = _v8sub(_v8mul(drv, ar3), _v8mul(div, ai3))
                nim3 = _v8add(_v8mul(div, ar3), _v8mul(drv, ai3))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
                ar2 = nre2
                ai2 = nim2
                ar3 = nre3
                ai3 = nim3
            end
            q = 0
            while q < i
                coeff = _tri_elem_ptr(ComplexF32, A, lda, r, r0 + q, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                crv = _v8splat(cr)
                civ = _v8splat(ci)
                ncrv = _v8splat(-cr)
                nciv = _v8splat(-ci)
                xr0 = _v8load(_padd(srp, q * 32 + 0))
                xi0 = _v8load(_padd(sip, q * 32 + 0))
                xr1 = _v8load(_padd(srp, q * 32 + 8))
                xi1 = _v8load(_padd(sip, q * 32 + 8))
                xr2 = _v8load(_padd(srp, q * 32 + 16))
                xi2 = _v8load(_padd(sip, q * 32 + 16))
                xr3 = _v8load(_padd(srp, q * 32 + 24))
                xi3 = _v8load(_padd(sip, q * 32 + 24))
                ar0 = _v8fmadd(crv, xr0, ar0)
                ar0 = _v8fmadd(nciv, xi0, ar0)
                ai0 = _v8fmadd(crv, xi0, ai0)
                ai0 = _v8fmadd(civ, xr0, ai0)
                ar1 = _v8fmadd(crv, xr1, ar1)
                ar1 = _v8fmadd(nciv, xi1, ar1)
                ai1 = _v8fmadd(crv, xi1, ai1)
                ai1 = _v8fmadd(civ, xr1, ai1)
                ar2 = _v8fmadd(crv, xr2, ar2)
                ar2 = _v8fmadd(nciv, xi2, ar2)
                ai2 = _v8fmadd(crv, xi2, ai2)
                ai2 = _v8fmadd(civ, xr2, ai2)
                ar3 = _v8fmadd(crv, xr3, ar3)
                ar3 = _v8fmadd(nciv, xi3, ar3)
                ai3 = _v8fmadd(crv, xi3, ai3)
                ai3 = _v8fmadd(civ, xr3, ai3)
                q += 1
            end
            _v8store!(_padd(srp, i * 32 + 0), ar0)
            _v8store!(_padd(srp, i * 32 + 8), ar1)
            _v8store!(_padd(srp, i * 32 + 16), ar2)
            _v8store!(_padd(srp, i * 32 + 24), ar3)
            _v8store!(_padd(sip, i * 32 + 0), ai0)
            _v8store!(_padd(sip, i * 32 + 8), ai1)
            _v8store!(_padd(sip, i * 32 + 16), ai2)
            _v8store!(_padd(sip, i * 32 + 24), ai3)
            i -= 1
        end
    else
        i = 0
        while i < jb
            r = r0 + i
            ar0 = _v8load(_padd(srp, i * 32 + 0))
            ar1 = _v8load(_padd(srp, i * 32 + 8))
            ar2 = _v8load(_padd(srp, i * 32 + 16))
            ar3 = _v8load(_padd(srp, i * 32 + 24))
            ai0 = _v8load(_padd(sip, i * 32 + 0))
            ai1 = _v8load(_padd(sip, i * 32 + 8))
            ai2 = _v8load(_padd(sip, i * 32 + 16))
            ai3 = _v8load(_padd(sip, i * 32 + 24))
            if !unit
                d = _tri_elem_ptr(ComplexF32, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                drv = _v8splat(dr)
                div = _v8splat(di)
                nre0 = _v8sub(_v8mul(drv, ar0), _v8mul(div, ai0))
                nim0 = _v8add(_v8mul(div, ar0), _v8mul(drv, ai0))
                nre1 = _v8sub(_v8mul(drv, ar1), _v8mul(div, ai1))
                nim1 = _v8add(_v8mul(div, ar1), _v8mul(drv, ai1))
                nre2 = _v8sub(_v8mul(drv, ar2), _v8mul(div, ai2))
                nim2 = _v8add(_v8mul(div, ar2), _v8mul(drv, ai2))
                nre3 = _v8sub(_v8mul(drv, ar3), _v8mul(div, ai3))
                nim3 = _v8add(_v8mul(div, ar3), _v8mul(drv, ai3))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
                ar2 = nre2
                ai2 = nim2
                ar3 = nre3
                ai3 = nim3
            end
            q = i + 1
            while q < jb
                coeff = _tri_elem_ptr(ComplexF32, A, lda, r, r0 + q, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                crv = _v8splat(cr)
                civ = _v8splat(ci)
                ncrv = _v8splat(-cr)
                nciv = _v8splat(-ci)
                xr0 = _v8load(_padd(srp, q * 32 + 0))
                xi0 = _v8load(_padd(sip, q * 32 + 0))
                xr1 = _v8load(_padd(srp, q * 32 + 8))
                xi1 = _v8load(_padd(sip, q * 32 + 8))
                xr2 = _v8load(_padd(srp, q * 32 + 16))
                xi2 = _v8load(_padd(sip, q * 32 + 16))
                xr3 = _v8load(_padd(srp, q * 32 + 24))
                xi3 = _v8load(_padd(sip, q * 32 + 24))
                ar0 = _v8fmadd(crv, xr0, ar0)
                ar0 = _v8fmadd(nciv, xi0, ar0)
                ai0 = _v8fmadd(crv, xi0, ai0)
                ai0 = _v8fmadd(civ, xr0, ai0)
                ar1 = _v8fmadd(crv, xr1, ar1)
                ar1 = _v8fmadd(nciv, xi1, ar1)
                ai1 = _v8fmadd(crv, xi1, ai1)
                ai1 = _v8fmadd(civ, xr1, ai1)
                ar2 = _v8fmadd(crv, xr2, ar2)
                ar2 = _v8fmadd(nciv, xi2, ar2)
                ai2 = _v8fmadd(crv, xi2, ai2)
                ai2 = _v8fmadd(civ, xr2, ai2)
                ar3 = _v8fmadd(crv, xr3, ar3)
                ar3 = _v8fmadd(nciv, xi3, ar3)
                ai3 = _v8fmadd(crv, xi3, ai3)
                ai3 = _v8fmadd(civ, xr3, ai3)
                q += 1
            end
            _v8store!(_padd(srp, i * 32 + 0), ar0)
            _v8store!(_padd(srp, i * 32 + 8), ar1)
            _v8store!(_padd(srp, i * 32 + 16), ar2)
            _v8store!(_padd(srp, i * 32 + 24), ar3)
            _v8store!(_padd(sip, i * 32 + 0), ai0)
            _v8store!(_padd(sip, i * 32 + 8), ai1)
            _v8store!(_padd(sip, i * 32 + 16), ai2)
            _v8store!(_padd(sip, i * 32 + 24), ai3)
            i += 1
        end
    end
    i = 0
    while i < jb
        i2 = i
        dst = _padd(B, (r0 + i) * ldb + c0)
        for l in 0:(32 - 1)
            re = unsafe_load(srp, i * 32 + l + 1)
            im = unsafe_load(sip, i * 32 + l + 1)
            unsafe_store!(dst, ComplexF32(re, im), l + 1)
        end
        i += 1
    end
    return nothing
end

@inline function _trmm_left_diag_f64_small!(
    A::Ptr{Float64},
    lda::Int,
    B::Ptr{Float64},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
)
    if !upper
        i = jb - 1
        while i >= 0
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(4), _padd(brow, 0))
            a1 = _vload(Val(4), _padd(brow, 4))
            if !unit
                d = _tri_elem_ptr(Float64, A, lda, r, r, tr, cj, false)
                a0 = _vscale(d, a0)
                a1 = _vscale(d, a1)
            end
            q = 0
            while q < i
                coeff = _tri_elem_ptr(Float64, A, lda, r, r0 + q, tr, cj, unit)
                rowq = _padd(B, (r0 + q) * ldb + c0)
                a0 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 0)), a0)
                a1 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 4)), a1)
                q += 1
            end
            _vstore!(Val(4), _padd(brow, 0), a0)
            _vstore!(Val(4), _padd(brow, 4), a1)
            i -= 1
        end
    else
        i = 0
        while i < jb
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(4), _padd(brow, 0))
            a1 = _vload(Val(4), _padd(brow, 4))
            if !unit
                d = _tri_elem_ptr(Float64, A, lda, r, r, tr, cj, false)
                a0 = _vscale(d, a0)
                a1 = _vscale(d, a1)
            end
            q = i + 1
            while q < jb
                coeff = _tri_elem_ptr(Float64, A, lda, r, r0 + q, tr, cj, unit)
                rowq = _padd(B, (r0 + q) * ldb + c0)
                a0 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 0)), a0)
                a1 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 4)), a1)
                q += 1
            end
            _vstore!(Val(4), _padd(brow, 0), a0)
            _vstore!(Val(4), _padd(brow, 4), a1)
            i += 1
        end
    end
    return nothing
end

@inline function _trmm_left_diag_f32_small!(
    A::Ptr{Float32},
    lda::Int,
    B::Ptr{Float32},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
)
    if !upper
        i = jb - 1
        while i >= 0
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(8), _padd(brow, 0))
            if !unit
                d = _tri_elem_ptr(Float32, A, lda, r, r, tr, cj, false)
                a0 = _vscale(d, a0)
            end
            q = 0
            while q < i
                coeff = _tri_elem_ptr(Float32, A, lda, r, r0 + q, tr, cj, unit)
                rowq = _padd(B, (r0 + q) * ldb + c0)
                a0 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 0)), a0)
                q += 1
            end
            _vstore!(Val(8), _padd(brow, 0), a0)
            i -= 1
        end
    else
        i = 0
        while i < jb
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(8), _padd(brow, 0))
            if !unit
                d = _tri_elem_ptr(Float32, A, lda, r, r, tr, cj, false)
                a0 = _vscale(d, a0)
            end
            q = i + 1
            while q < jb
                coeff = _tri_elem_ptr(Float32, A, lda, r, r0 + q, tr, cj, unit)
                rowq = _padd(B, (r0 + q) * ldb + c0)
                a0 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 0)), a0)
                q += 1
            end
            _vstore!(Val(8), _padd(brow, 0), a0)
            i += 1
        end
    end
    return nothing
end

@inline function _trmm_left_diag_cplx_f64_small!(
    ::Type{ComplexF64},
    A::Ptr{ComplexF64},
    lda::Int,
    B::Ptr{ComplexF64},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF64},
)
    R = _real_type(ComplexF64)
    CB = 8
    VW = 4
    srp = _as_realptr(R, scratch)
    sip = _padd(srp, jb * CB)
    i = 0
    while i < jb
        i2 = i
        src = _padd(B, (r0 + i) * ldb + c0)
        sre = _padd(srp, i * 8)
        sim = _padd(sip, i * 8)
        for u in 0:(2 - 1)
            _split_cplx4!(_padd(sre, u * 4), _padd(sim, u * 4), _padd(src, u * 4))
        end
        i += 1
    end
    if !upper
        i = jb - 1
        while i >= 0
            r = r0 + i
            ar0 = _v4load(_padd(srp, i * 8 + 0))
            ar1 = _v4load(_padd(srp, i * 8 + 4))
            ai0 = _v4load(_padd(sip, i * 8 + 0))
            ai1 = _v4load(_padd(sip, i * 8 + 4))
            if !unit
                d = _tri_elem_ptr(ComplexF64, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                drv = _v4splat(dr)
                div = _v4splat(di)
                nre0 = _v4sub(_v4mul(drv, ar0), _v4mul(div, ai0))
                nim0 = _v4add(_v4mul(div, ar0), _v4mul(drv, ai0))
                nre1 = _v4sub(_v4mul(drv, ar1), _v4mul(div, ai1))
                nim1 = _v4add(_v4mul(div, ar1), _v4mul(drv, ai1))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
            end
            q = 0
            while q < i
                coeff = _tri_elem_ptr(ComplexF64, A, lda, r, r0 + q, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                crv = _v4splat(cr)
                civ = _v4splat(ci)
                nciv = _v4splat(-ci)
                xr0 = _v4load(_padd(srp, q * 8 + 0))
                xi0 = _v4load(_padd(sip, q * 8 + 0))
                xr1 = _v4load(_padd(srp, q * 8 + 4))
                xi1 = _v4load(_padd(sip, q * 8 + 4))
                ar0 = _v4fmadd(crv, xr0, ar0)
                ar0 = _v4fmadd(nciv, xi0, ar0)
                ai0 = _v4fmadd(crv, xi0, ai0)
                ai0 = _v4fmadd(civ, xr0, ai0)
                ar1 = _v4fmadd(crv, xr1, ar1)
                ar1 = _v4fmadd(nciv, xi1, ar1)
                ai1 = _v4fmadd(crv, xi1, ai1)
                ai1 = _v4fmadd(civ, xr1, ai1)
                q += 1
            end
            _v4store!(_padd(srp, i * 8 + 0), ar0)
            _v4store!(_padd(srp, i * 8 + 4), ar1)
            _v4store!(_padd(sip, i * 8 + 0), ai0)
            _v4store!(_padd(sip, i * 8 + 4), ai1)
            i -= 1
        end
    else
        i = 0
        while i < jb
            r = r0 + i
            ar0 = _v4load(_padd(srp, i * 8 + 0))
            ar1 = _v4load(_padd(srp, i * 8 + 4))
            ai0 = _v4load(_padd(sip, i * 8 + 0))
            ai1 = _v4load(_padd(sip, i * 8 + 4))
            if !unit
                d = _tri_elem_ptr(ComplexF64, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                drv = _v4splat(dr)
                div = _v4splat(di)
                nre0 = _v4sub(_v4mul(drv, ar0), _v4mul(div, ai0))
                nim0 = _v4add(_v4mul(div, ar0), _v4mul(drv, ai0))
                nre1 = _v4sub(_v4mul(drv, ar1), _v4mul(div, ai1))
                nim1 = _v4add(_v4mul(div, ar1), _v4mul(drv, ai1))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
            end
            q = i + 1
            while q < jb
                coeff = _tri_elem_ptr(ComplexF64, A, lda, r, r0 + q, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                crv = _v4splat(cr)
                civ = _v4splat(ci)
                nciv = _v4splat(-ci)
                xr0 = _v4load(_padd(srp, q * 8 + 0))
                xi0 = _v4load(_padd(sip, q * 8 + 0))
                xr1 = _v4load(_padd(srp, q * 8 + 4))
                xi1 = _v4load(_padd(sip, q * 8 + 4))
                ar0 = _v4fmadd(crv, xr0, ar0)
                ar0 = _v4fmadd(nciv, xi0, ar0)
                ai0 = _v4fmadd(crv, xi0, ai0)
                ai0 = _v4fmadd(civ, xr0, ai0)
                ar1 = _v4fmadd(crv, xr1, ar1)
                ar1 = _v4fmadd(nciv, xi1, ar1)
                ai1 = _v4fmadd(crv, xi1, ai1)
                ai1 = _v4fmadd(civ, xr1, ai1)
                q += 1
            end
            _v4store!(_padd(srp, i * 8 + 0), ar0)
            _v4store!(_padd(srp, i * 8 + 4), ar1)
            _v4store!(_padd(sip, i * 8 + 0), ai0)
            _v4store!(_padd(sip, i * 8 + 4), ai1)
            i += 1
        end
    end
    i = 0
    while i < jb
        i2 = i
        dst = _padd(B, (r0 + i) * ldb + c0)
        for l in 0:(8 - 1)
            re = unsafe_load(srp, i * 8 + l + 1)
            im = unsafe_load(sip, i * 8 + l + 1)
            unsafe_store!(dst, ComplexF64(re, im), l + 1)
        end
        i += 1
    end
    return nothing
end

@inline function _trmm_left_diag_cplx_f32_small!(
    ::Type{ComplexF32},
    A::Ptr{ComplexF32},
    lda::Int,
    B::Ptr{ComplexF32},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF32},
)
    R = _real_type(ComplexF32)
    CB = 8
    VW = 8
    srp = _as_realptr(R, scratch)
    sip = _padd(srp, jb * CB)
    i = 0
    while i < jb
        i2 = i
        src = _padd(B, (r0 + i) * ldb + c0)
        sre = _padd(srp, i * 8)
        sim = _padd(sip, i * 8)
        for u in 0:(1 - 1)
            _split_cplx8!(_padd(sre, u * 8), _padd(sim, u * 8), _padd(src, u * 8))
        end
        i += 1
    end
    if !upper
        i = jb - 1
        while i >= 0
            r = r0 + i
            ar0 = _v8load(_padd(srp, i * 8 + 0))
            ai0 = _v8load(_padd(sip, i * 8 + 0))
            if !unit
                d = _tri_elem_ptr(ComplexF32, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                drv = _v8splat(dr)
                div = _v8splat(di)
                nre0 = _v8sub(_v8mul(drv, ar0), _v8mul(div, ai0))
                nim0 = _v8add(_v8mul(div, ar0), _v8mul(drv, ai0))
                ar0 = nre0
                ai0 = nim0
            end
            q = 0
            while q < i
                coeff = _tri_elem_ptr(ComplexF32, A, lda, r, r0 + q, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                crv = _v8splat(cr)
                civ = _v8splat(ci)
                nciv = _v8splat(-ci)
                xr0 = _v8load(_padd(srp, q * 8 + 0))
                xi0 = _v8load(_padd(sip, q * 8 + 0))
                ar0 = _v8fmadd(crv, xr0, ar0)
                ar0 = _v8fmadd(nciv, xi0, ar0)
                ai0 = _v8fmadd(crv, xi0, ai0)
                ai0 = _v8fmadd(civ, xr0, ai0)
                q += 1
            end
            _v8store!(_padd(srp, i * 8 + 0), ar0)
            _v8store!(_padd(sip, i * 8 + 0), ai0)
            i -= 1
        end
    else
        i = 0
        while i < jb
            r = r0 + i
            ar0 = _v8load(_padd(srp, i * 8 + 0))
            ai0 = _v8load(_padd(sip, i * 8 + 0))
            if !unit
                d = _tri_elem_ptr(ComplexF32, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                drv = _v8splat(dr)
                div = _v8splat(di)
                nre0 = _v8sub(_v8mul(drv, ar0), _v8mul(div, ai0))
                nim0 = _v8add(_v8mul(div, ar0), _v8mul(drv, ai0))
                ar0 = nre0
                ai0 = nim0
            end
            q = i + 1
            while q < jb
                coeff = _tri_elem_ptr(ComplexF32, A, lda, r, r0 + q, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                crv = _v8splat(cr)
                civ = _v8splat(ci)
                nciv = _v8splat(-ci)
                xr0 = _v8load(_padd(srp, q * 8 + 0))
                xi0 = _v8load(_padd(sip, q * 8 + 0))
                ar0 = _v8fmadd(crv, xr0, ar0)
                ar0 = _v8fmadd(nciv, xi0, ar0)
                ai0 = _v8fmadd(crv, xi0, ai0)
                ai0 = _v8fmadd(civ, xr0, ai0)
                q += 1
            end
            _v8store!(_padd(srp, i * 8 + 0), ar0)
            _v8store!(_padd(sip, i * 8 + 0), ai0)
            i += 1
        end
    end
    i = 0
    while i < jb
        i2 = i
        dst = _padd(B, (r0 + i) * ldb + c0)
        for l in 0:(8 - 1)
            re = unsafe_load(srp, i * 8 + l + 1)
            im = unsafe_load(sip, i * 8 + l + 1)
            unsafe_store!(dst, ComplexF32(re, im), l + 1)
        end
        i += 1
    end
    return nothing
end

@inline function _trsm_left_diag_f64_small!(
    A::Ptr{Float64},
    lda::Int,
    B::Ptr{Float64},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
)
    if !upper
        i = 0
        while i < jb
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(4), _padd(brow, 0))
            a1 = _vload(Val(4), _padd(brow, 4))
            j = 0
            while j < i
                coeff = _tri_elem_ptr(Float64, A, lda, r, r0 + j, tr, cj, unit)
                rowj = _padd(B, (r0 + j) * ldb + c0)
                a0 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 0)), a0)
                a1 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 4)), a1)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(Float64, A, lda, r, r, tr, cj, false)
                a0 = _v4div(a0, d)
                a1 = _v4div(a1, d)
            end
            _vstore!(Val(4), _padd(brow, 0), a0)
            _vstore!(Val(4), _padd(brow, 4), a1)
            i += 1
        end
    else
        i = jb - 1
        while i >= 0
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(4), _padd(brow, 0))
            a1 = _vload(Val(4), _padd(brow, 4))
            j = i + 1
            while j < jb
                coeff = _tri_elem_ptr(Float64, A, lda, r, r0 + j, tr, cj, unit)
                rowj = _padd(B, (r0 + j) * ldb + c0)
                a0 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 0)), a0)
                a1 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 4)), a1)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(Float64, A, lda, r, r, tr, cj, false)
                a0 = _v4div(a0, d)
                a1 = _v4div(a1, d)
            end
            _vstore!(Val(4), _padd(brow, 0), a0)
            _vstore!(Val(4), _padd(brow, 4), a1)
            i -= 1
        end
    end
    return nothing
end

@inline function _trsm_left_diag_f32_small!(
    A::Ptr{Float32},
    lda::Int,
    B::Ptr{Float32},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
)
    if !upper
        i = 0
        while i < jb
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(8), _padd(brow, 0))
            j = 0
            while j < i
                coeff = _tri_elem_ptr(Float32, A, lda, r, r0 + j, tr, cj, unit)
                rowj = _padd(B, (r0 + j) * ldb + c0)
                a0 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 0)), a0)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(Float32, A, lda, r, r, tr, cj, false)
                a0 = _v8div(a0, d)
            end
            _vstore!(Val(8), _padd(brow, 0), a0)
            i += 1
        end
    else
        i = jb - 1
        while i >= 0
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(8), _padd(brow, 0))
            j = i + 1
            while j < jb
                coeff = _tri_elem_ptr(Float32, A, lda, r, r0 + j, tr, cj, unit)
                rowj = _padd(B, (r0 + j) * ldb + c0)
                a0 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 0)), a0)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(Float32, A, lda, r, r, tr, cj, false)
                a0 = _v8div(a0, d)
            end
            _vstore!(Val(8), _padd(brow, 0), a0)
            i -= 1
        end
    end
    return nothing
end

@inline function _trsm_left_diag_cplx_f64_small!(
    ::Type{ComplexF64},
    A::Ptr{ComplexF64},
    lda::Int,
    B::Ptr{ComplexF64},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF64},
)
    R = _real_type(ComplexF64)
    CB = 8
    VW = 4
    srp = _as_realptr(R, scratch)
    sip = _padd(srp, jb * CB)
    i = 0
    while i < jb
        i2 = i
        src = _padd(B, (r0 + i) * ldb + c0)
        sre = _padd(srp, i * 8)
        sim = _padd(sip, i * 8)
        for u in 0:(2 - 1)
            _split_cplx4!(_padd(sre, u * 4), _padd(sim, u * 4), _padd(src, u * 4))
        end
        i += 1
    end
    if !upper
        i = 0
        while i < jb
            r = r0 + i
            ar0 = _v4load(_padd(srp, i * 8 + 0))
            ar1 = _v4load(_padd(srp, i * 8 + 4))
            ai0 = _v4load(_padd(sip, i * 8 + 0))
            ai1 = _v4load(_padd(sip, i * 8 + 4))
            j = 0
            while j < i
                coeff = _tri_elem_ptr(ComplexF64, A, lda, r, r0 + j, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                ncrv = _v4splat(-cr)
                civ = _v4splat(ci)
                nciv = _v4splat(-ci)
                xr0 = _v4load(_padd(srp, j * 8 + 0))
                xi0 = _v4load(_padd(sip, j * 8 + 0))
                xr1 = _v4load(_padd(srp, j * 8 + 4))
                xi1 = _v4load(_padd(sip, j * 8 + 4))
                ar0 = _v4fmadd(ncrv, xr0, ar0)
                ar0 = _v4fmadd(civ, xi0, ar0)
                ai0 = _v4fmadd(ncrv, xi0, ai0)
                ai0 = _v4fmadd(nciv, xr0, ai0)
                ar1 = _v4fmadd(ncrv, xr1, ar1)
                ar1 = _v4fmadd(civ, xi1, ar1)
                ai1 = _v4fmadd(ncrv, xi1, ai1)
                ai1 = _v4fmadd(nciv, xr1, ai1)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(ComplexF64, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                pr, pi = _crecip_parts(dr, di)
                prv = _v4splat(pr)
                piv = _v4splat(pi)
                nre0 = _v4add(_v4mul(prv, ar0), _v4mul(piv, ai0))
                nim0 = _v4sub(_v4mul(prv, ai0), _v4mul(piv, ar0))
                nre1 = _v4add(_v4mul(prv, ar1), _v4mul(piv, ai1))
                nim1 = _v4sub(_v4mul(prv, ai1), _v4mul(piv, ar1))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
            end
            _v4store!(_padd(srp, i * 8 + 0), ar0)
            _v4store!(_padd(srp, i * 8 + 4), ar1)
            _v4store!(_padd(sip, i * 8 + 0), ai0)
            _v4store!(_padd(sip, i * 8 + 4), ai1)
            i += 1
        end
    else
        i = jb - 1
        while i >= 0
            r = r0 + i
            ar0 = _v4load(_padd(srp, i * 8 + 0))
            ar1 = _v4load(_padd(srp, i * 8 + 4))
            ai0 = _v4load(_padd(sip, i * 8 + 0))
            ai1 = _v4load(_padd(sip, i * 8 + 4))
            j = i + 1
            while j < jb
                coeff = _tri_elem_ptr(ComplexF64, A, lda, r, r0 + j, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                ncrv = _v4splat(-cr)
                civ = _v4splat(ci)
                nciv = _v4splat(-ci)
                xr0 = _v4load(_padd(srp, j * 8 + 0))
                xi0 = _v4load(_padd(sip, j * 8 + 0))
                xr1 = _v4load(_padd(srp, j * 8 + 4))
                xi1 = _v4load(_padd(sip, j * 8 + 4))
                ar0 = _v4fmadd(ncrv, xr0, ar0)
                ar0 = _v4fmadd(civ, xi0, ar0)
                ai0 = _v4fmadd(ncrv, xi0, ai0)
                ai0 = _v4fmadd(nciv, xr0, ai0)
                ar1 = _v4fmadd(ncrv, xr1, ar1)
                ar1 = _v4fmadd(civ, xi1, ar1)
                ai1 = _v4fmadd(ncrv, xi1, ai1)
                ai1 = _v4fmadd(nciv, xr1, ai1)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(ComplexF64, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                pr, pi = _crecip_parts(dr, di)
                prv = _v4splat(pr)
                piv = _v4splat(pi)
                nre0 = _v4add(_v4mul(prv, ar0), _v4mul(piv, ai0))
                nim0 = _v4sub(_v4mul(prv, ai0), _v4mul(piv, ar0))
                nre1 = _v4add(_v4mul(prv, ar1), _v4mul(piv, ai1))
                nim1 = _v4sub(_v4mul(prv, ai1), _v4mul(piv, ar1))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
            end
            _v4store!(_padd(srp, i * 8 + 0), ar0)
            _v4store!(_padd(srp, i * 8 + 4), ar1)
            _v4store!(_padd(sip, i * 8 + 0), ai0)
            _v4store!(_padd(sip, i * 8 + 4), ai1)
            i -= 1
        end
    end
    i = 0
    while i < jb
        i2 = i
        dst = _padd(B, (r0 + i) * ldb + c0)
        for l in 0:(8 - 1)
            re = unsafe_load(srp, i * 8 + l + 1)
            im = unsafe_load(sip, i * 8 + l + 1)
            unsafe_store!(dst, ComplexF64(re, im), l + 1)
        end
        i += 1
    end
    return nothing
end

@inline function _trsm_left_diag_cplx_f32_small!(
    ::Type{ComplexF32},
    A::Ptr{ComplexF32},
    lda::Int,
    B::Ptr{ComplexF32},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF32},
)
    R = _real_type(ComplexF32)
    CB = 8
    VW = 8
    srp = _as_realptr(R, scratch)
    sip = _padd(srp, jb * CB)
    i = 0
    while i < jb
        i2 = i
        src = _padd(B, (r0 + i) * ldb + c0)
        sre = _padd(srp, i * 8)
        sim = _padd(sip, i * 8)
        for u in 0:(1 - 1)
            _split_cplx8!(_padd(sre, u * 8), _padd(sim, u * 8), _padd(src, u * 8))
        end
        i += 1
    end
    if !upper
        i = 0
        while i < jb
            r = r0 + i
            ar0 = _v8load(_padd(srp, i * 8 + 0))
            ai0 = _v8load(_padd(sip, i * 8 + 0))
            j = 0
            while j < i
                coeff = _tri_elem_ptr(ComplexF32, A, lda, r, r0 + j, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                ncrv = _v8splat(-cr)
                civ = _v8splat(ci)
                nciv = _v8splat(-ci)
                xr0 = _v8load(_padd(srp, j * 8 + 0))
                xi0 = _v8load(_padd(sip, j * 8 + 0))
                ar0 = _v8fmadd(ncrv, xr0, ar0)
                ar0 = _v8fmadd(civ, xi0, ar0)
                ai0 = _v8fmadd(ncrv, xi0, ai0)
                ai0 = _v8fmadd(nciv, xr0, ai0)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(ComplexF32, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                pr, pi = _crecip_parts(dr, di)
                prv = _v8splat(pr)
                piv = _v8splat(pi)
                nre0 = _v8add(_v8mul(prv, ar0), _v8mul(piv, ai0))
                nim0 = _v8sub(_v8mul(prv, ai0), _v8mul(piv, ar0))
                ar0 = nre0
                ai0 = nim0
            end
            _v8store!(_padd(srp, i * 8 + 0), ar0)
            _v8store!(_padd(sip, i * 8 + 0), ai0)
            i += 1
        end
    else
        i = jb - 1
        while i >= 0
            r = r0 + i
            ar0 = _v8load(_padd(srp, i * 8 + 0))
            ai0 = _v8load(_padd(sip, i * 8 + 0))
            j = i + 1
            while j < jb
                coeff = _tri_elem_ptr(ComplexF32, A, lda, r, r0 + j, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                ncrv = _v8splat(-cr)
                civ = _v8splat(ci)
                nciv = _v8splat(-ci)
                xr0 = _v8load(_padd(srp, j * 8 + 0))
                xi0 = _v8load(_padd(sip, j * 8 + 0))
                ar0 = _v8fmadd(ncrv, xr0, ar0)
                ar0 = _v8fmadd(civ, xi0, ar0)
                ai0 = _v8fmadd(ncrv, xi0, ai0)
                ai0 = _v8fmadd(nciv, xr0, ai0)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(ComplexF32, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                pr, pi = _crecip_parts(dr, di)
                prv = _v8splat(pr)
                piv = _v8splat(pi)
                nre0 = _v8add(_v8mul(prv, ar0), _v8mul(piv, ai0))
                nim0 = _v8sub(_v8mul(prv, ai0), _v8mul(piv, ar0))
                ar0 = nre0
                ai0 = nim0
            end
            _v8store!(_padd(srp, i * 8 + 0), ar0)
            _v8store!(_padd(sip, i * 8 + 0), ai0)
            i -= 1
        end
    end
    i = 0
    while i < jb
        i2 = i
        dst = _padd(B, (r0 + i) * ldb + c0)
        for l in 0:(8 - 1)
            re = unsafe_load(srp, i * 8 + l + 1)
            im = unsafe_load(sip, i * 8 + l + 1)
            unsafe_store!(dst, ComplexF32(re, im), l + 1)
        end
        i += 1
    end
    return nothing
end

@inline function _trmm_left_diag_f64_mid!(
    A::Ptr{Float64},
    lda::Int,
    B::Ptr{Float64},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
)
    if !upper
        i = jb - 1
        while i >= 0
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(4), _padd(brow, 0))
            a1 = _vload(Val(4), _padd(brow, 4))
            a2 = _vload(Val(4), _padd(brow, 8))
            a3 = _vload(Val(4), _padd(brow, 12))
            if !unit
                d = _tri_elem_ptr(Float64, A, lda, r, r, tr, cj, false)
                a0 = _vscale(d, a0)
                a1 = _vscale(d, a1)
                a2 = _vscale(d, a2)
                a3 = _vscale(d, a3)
            end
            q = 0
            while q < i
                coeff = _tri_elem_ptr(Float64, A, lda, r, r0 + q, tr, cj, unit)
                rowq = _padd(B, (r0 + q) * ldb + c0)
                a0 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 0)), a0)
                a1 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 4)), a1)
                a2 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 8)), a2)
                a3 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 12)), a3)
                q += 1
            end
            _vstore!(Val(4), _padd(brow, 0), a0)
            _vstore!(Val(4), _padd(brow, 4), a1)
            _vstore!(Val(4), _padd(brow, 8), a2)
            _vstore!(Val(4), _padd(brow, 12), a3)
            i -= 1
        end
    else
        i = 0
        while i < jb
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(4), _padd(brow, 0))
            a1 = _vload(Val(4), _padd(brow, 4))
            a2 = _vload(Val(4), _padd(brow, 8))
            a3 = _vload(Val(4), _padd(brow, 12))
            if !unit
                d = _tri_elem_ptr(Float64, A, lda, r, r, tr, cj, false)
                a0 = _vscale(d, a0)
                a1 = _vscale(d, a1)
                a2 = _vscale(d, a2)
                a3 = _vscale(d, a3)
            end
            q = i + 1
            while q < jb
                coeff = _tri_elem_ptr(Float64, A, lda, r, r0 + q, tr, cj, unit)
                rowq = _padd(B, (r0 + q) * ldb + c0)
                a0 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 0)), a0)
                a1 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 4)), a1)
                a2 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 8)), a2)
                a3 = _vmuladd(coeff, _vload(Val(4), _padd(rowq, 12)), a3)
                q += 1
            end
            _vstore!(Val(4), _padd(brow, 0), a0)
            _vstore!(Val(4), _padd(brow, 4), a1)
            _vstore!(Val(4), _padd(brow, 8), a2)
            _vstore!(Val(4), _padd(brow, 12), a3)
            i += 1
        end
    end
    return nothing
end

@inline function _trmm_left_diag_f32_mid!(
    A::Ptr{Float32},
    lda::Int,
    B::Ptr{Float32},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
)
    if !upper
        i = jb - 1
        while i >= 0
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(8), _padd(brow, 0))
            a1 = _vload(Val(8), _padd(brow, 8))
            if !unit
                d = _tri_elem_ptr(Float32, A, lda, r, r, tr, cj, false)
                a0 = _vscale(d, a0)
                a1 = _vscale(d, a1)
            end
            q = 0
            while q < i
                coeff = _tri_elem_ptr(Float32, A, lda, r, r0 + q, tr, cj, unit)
                rowq = _padd(B, (r0 + q) * ldb + c0)
                a0 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 0)), a0)
                a1 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 8)), a1)
                q += 1
            end
            _vstore!(Val(8), _padd(brow, 0), a0)
            _vstore!(Val(8), _padd(brow, 8), a1)
            i -= 1
        end
    else
        i = 0
        while i < jb
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(8), _padd(brow, 0))
            a1 = _vload(Val(8), _padd(brow, 8))
            if !unit
                d = _tri_elem_ptr(Float32, A, lda, r, r, tr, cj, false)
                a0 = _vscale(d, a0)
                a1 = _vscale(d, a1)
            end
            q = i + 1
            while q < jb
                coeff = _tri_elem_ptr(Float32, A, lda, r, r0 + q, tr, cj, unit)
                rowq = _padd(B, (r0 + q) * ldb + c0)
                a0 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 0)), a0)
                a1 = _vmuladd(coeff, _vload(Val(8), _padd(rowq, 8)), a1)
                q += 1
            end
            _vstore!(Val(8), _padd(brow, 0), a0)
            _vstore!(Val(8), _padd(brow, 8), a1)
            i += 1
        end
    end
    return nothing
end

@inline function _trmm_left_diag_cplx_f32_mid!(
    ::Type{ComplexF32},
    A::Ptr{ComplexF32},
    lda::Int,
    B::Ptr{ComplexF32},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF32},
)
    R = _real_type(ComplexF32)
    CB = 16
    VW = 8
    srp = _as_realptr(R, scratch)
    sip = _padd(srp, jb * CB)
    i = 0
    while i < jb
        i2 = i
        src = _padd(B, (r0 + i) * ldb + c0)
        sre = _padd(srp, i * 16)
        sim = _padd(sip, i * 16)
        for u in 0:(2 - 1)
            _split_cplx8!(_padd(sre, u * 8), _padd(sim, u * 8), _padd(src, u * 8))
        end
        i += 1
    end
    if !upper
        i = jb - 1
        while i >= 0
            r = r0 + i
            ar0 = _v8load(_padd(srp, i * 16 + 0))
            ar1 = _v8load(_padd(srp, i * 16 + 8))
            ai0 = _v8load(_padd(sip, i * 16 + 0))
            ai1 = _v8load(_padd(sip, i * 16 + 8))
            if !unit
                d = _tri_elem_ptr(ComplexF32, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                drv = _v8splat(dr)
                div = _v8splat(di)
                nre0 = _v8sub(_v8mul(drv, ar0), _v8mul(div, ai0))
                nim0 = _v8add(_v8mul(div, ar0), _v8mul(drv, ai0))
                nre1 = _v8sub(_v8mul(drv, ar1), _v8mul(div, ai1))
                nim1 = _v8add(_v8mul(div, ar1), _v8mul(drv, ai1))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
            end
            q = 0
            while q < i
                coeff = _tri_elem_ptr(ComplexF32, A, lda, r, r0 + q, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                crv = _v8splat(cr)
                civ = _v8splat(ci)
                nciv = _v8splat(-ci)
                xr0 = _v8load(_padd(srp, q * 16 + 0))
                xi0 = _v8load(_padd(sip, q * 16 + 0))
                xr1 = _v8load(_padd(srp, q * 16 + 8))
                xi1 = _v8load(_padd(sip, q * 16 + 8))
                ar0 = _v8fmadd(crv, xr0, ar0)
                ar0 = _v8fmadd(nciv, xi0, ar0)
                ai0 = _v8fmadd(crv, xi0, ai0)
                ai0 = _v8fmadd(civ, xr0, ai0)
                ar1 = _v8fmadd(crv, xr1, ar1)
                ar1 = _v8fmadd(nciv, xi1, ar1)
                ai1 = _v8fmadd(crv, xi1, ai1)
                ai1 = _v8fmadd(civ, xr1, ai1)
                q += 1
            end
            _v8store!(_padd(srp, i * 16 + 0), ar0)
            _v8store!(_padd(srp, i * 16 + 8), ar1)
            _v8store!(_padd(sip, i * 16 + 0), ai0)
            _v8store!(_padd(sip, i * 16 + 8), ai1)
            i -= 1
        end
    else
        i = 0
        while i < jb
            r = r0 + i
            ar0 = _v8load(_padd(srp, i * 16 + 0))
            ar1 = _v8load(_padd(srp, i * 16 + 8))
            ai0 = _v8load(_padd(sip, i * 16 + 0))
            ai1 = _v8load(_padd(sip, i * 16 + 8))
            if !unit
                d = _tri_elem_ptr(ComplexF32, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                drv = _v8splat(dr)
                div = _v8splat(di)
                nre0 = _v8sub(_v8mul(drv, ar0), _v8mul(div, ai0))
                nim0 = _v8add(_v8mul(div, ar0), _v8mul(drv, ai0))
                nre1 = _v8sub(_v8mul(drv, ar1), _v8mul(div, ai1))
                nim1 = _v8add(_v8mul(div, ar1), _v8mul(drv, ai1))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
            end
            q = i + 1
            while q < jb
                coeff = _tri_elem_ptr(ComplexF32, A, lda, r, r0 + q, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                crv = _v8splat(cr)
                civ = _v8splat(ci)
                nciv = _v8splat(-ci)
                xr0 = _v8load(_padd(srp, q * 16 + 0))
                xi0 = _v8load(_padd(sip, q * 16 + 0))
                xr1 = _v8load(_padd(srp, q * 16 + 8))
                xi1 = _v8load(_padd(sip, q * 16 + 8))
                ar0 = _v8fmadd(crv, xr0, ar0)
                ar0 = _v8fmadd(nciv, xi0, ar0)
                ai0 = _v8fmadd(crv, xi0, ai0)
                ai0 = _v8fmadd(civ, xr0, ai0)
                ar1 = _v8fmadd(crv, xr1, ar1)
                ar1 = _v8fmadd(nciv, xi1, ar1)
                ai1 = _v8fmadd(crv, xi1, ai1)
                ai1 = _v8fmadd(civ, xr1, ai1)
                q += 1
            end
            _v8store!(_padd(srp, i * 16 + 0), ar0)
            _v8store!(_padd(srp, i * 16 + 8), ar1)
            _v8store!(_padd(sip, i * 16 + 0), ai0)
            _v8store!(_padd(sip, i * 16 + 8), ai1)
            i += 1
        end
    end
    i = 0
    while i < jb
        i2 = i
        dst = _padd(B, (r0 + i) * ldb + c0)
        for l in 0:(16 - 1)
            re = unsafe_load(srp, i * 16 + l + 1)
            im = unsafe_load(sip, i * 16 + l + 1)
            unsafe_store!(dst, ComplexF32(re, im), l + 1)
        end
        i += 1
    end
    return nothing
end

@inline function _trsm_left_diag_f64_mid!(
    A::Ptr{Float64},
    lda::Int,
    B::Ptr{Float64},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
)
    if !upper
        i = 0
        while i < jb
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(4), _padd(brow, 0))
            a1 = _vload(Val(4), _padd(brow, 4))
            a2 = _vload(Val(4), _padd(brow, 8))
            a3 = _vload(Val(4), _padd(brow, 12))
            j = 0
            while j < i
                coeff = _tri_elem_ptr(Float64, A, lda, r, r0 + j, tr, cj, unit)
                rowj = _padd(B, (r0 + j) * ldb + c0)
                a0 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 0)), a0)
                a1 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 4)), a1)
                a2 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 8)), a2)
                a3 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 12)), a3)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(Float64, A, lda, r, r, tr, cj, false)
                a0 = _v4div(a0, d)
                a1 = _v4div(a1, d)
                a2 = _v4div(a2, d)
                a3 = _v4div(a3, d)
            end
            _vstore!(Val(4), _padd(brow, 0), a0)
            _vstore!(Val(4), _padd(brow, 4), a1)
            _vstore!(Val(4), _padd(brow, 8), a2)
            _vstore!(Val(4), _padd(brow, 12), a3)
            i += 1
        end
    else
        i = jb - 1
        while i >= 0
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(4), _padd(brow, 0))
            a1 = _vload(Val(4), _padd(brow, 4))
            a2 = _vload(Val(4), _padd(brow, 8))
            a3 = _vload(Val(4), _padd(brow, 12))
            j = i + 1
            while j < jb
                coeff = _tri_elem_ptr(Float64, A, lda, r, r0 + j, tr, cj, unit)
                rowj = _padd(B, (r0 + j) * ldb + c0)
                a0 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 0)), a0)
                a1 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 4)), a1)
                a2 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 8)), a2)
                a3 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 12)), a3)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(Float64, A, lda, r, r, tr, cj, false)
                a0 = _v4div(a0, d)
                a1 = _v4div(a1, d)
                a2 = _v4div(a2, d)
                a3 = _v4div(a3, d)
            end
            _vstore!(Val(4), _padd(brow, 0), a0)
            _vstore!(Val(4), _padd(brow, 4), a1)
            _vstore!(Val(4), _padd(brow, 8), a2)
            _vstore!(Val(4), _padd(brow, 12), a3)
            i -= 1
        end
    end
    return nothing
end

@inline function _trsm_left_diag_f32_mid!(
    A::Ptr{Float32},
    lda::Int,
    B::Ptr{Float32},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
)
    if !upper
        i = 0
        while i < jb
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(8), _padd(brow, 0))
            a1 = _vload(Val(8), _padd(brow, 8))
            j = 0
            while j < i
                coeff = _tri_elem_ptr(Float32, A, lda, r, r0 + j, tr, cj, unit)
                rowj = _padd(B, (r0 + j) * ldb + c0)
                a0 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 0)), a0)
                a1 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 8)), a1)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(Float32, A, lda, r, r, tr, cj, false)
                a0 = _v8div(a0, d)
                a1 = _v8div(a1, d)
            end
            _vstore!(Val(8), _padd(brow, 0), a0)
            _vstore!(Val(8), _padd(brow, 8), a1)
            i += 1
        end
    else
        i = jb - 1
        while i >= 0
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(8), _padd(brow, 0))
            a1 = _vload(Val(8), _padd(brow, 8))
            j = i + 1
            while j < jb
                coeff = _tri_elem_ptr(Float32, A, lda, r, r0 + j, tr, cj, unit)
                rowj = _padd(B, (r0 + j) * ldb + c0)
                a0 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 0)), a0)
                a1 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 8)), a1)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(Float32, A, lda, r, r, tr, cj, false)
                a0 = _v8div(a0, d)
                a1 = _v8div(a1, d)
            end
            _vstore!(Val(8), _padd(brow, 0), a0)
            _vstore!(Val(8), _padd(brow, 8), a1)
            i -= 1
        end
    end
    return nothing
end

@inline function _trsm_left_diag_cplx_f32_mid!(
    ::Type{ComplexF32},
    A::Ptr{ComplexF32},
    lda::Int,
    B::Ptr{ComplexF32},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF32},
)
    R = _real_type(ComplexF32)
    CB = 16
    VW = 8
    srp = _as_realptr(R, scratch)
    sip = _padd(srp, jb * CB)
    i = 0
    while i < jb
        i2 = i
        src = _padd(B, (r0 + i) * ldb + c0)
        sre = _padd(srp, i * 16)
        sim = _padd(sip, i * 16)
        for u in 0:(2 - 1)
            _split_cplx8!(_padd(sre, u * 8), _padd(sim, u * 8), _padd(src, u * 8))
        end
        i += 1
    end
    if !upper
        i = 0
        while i < jb
            r = r0 + i
            ar0 = _v8load(_padd(srp, i * 16 + 0))
            ar1 = _v8load(_padd(srp, i * 16 + 8))
            ai0 = _v8load(_padd(sip, i * 16 + 0))
            ai1 = _v8load(_padd(sip, i * 16 + 8))
            j = 0
            while j < i
                coeff = _tri_elem_ptr(ComplexF32, A, lda, r, r0 + j, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                ncrv = _v8splat(-cr)
                civ = _v8splat(ci)
                nciv = _v8splat(-ci)
                xr0 = _v8load(_padd(srp, j * 16 + 0))
                xi0 = _v8load(_padd(sip, j * 16 + 0))
                xr1 = _v8load(_padd(srp, j * 16 + 8))
                xi1 = _v8load(_padd(sip, j * 16 + 8))
                ar0 = _v8fmadd(ncrv, xr0, ar0)
                ar0 = _v8fmadd(civ, xi0, ar0)
                ai0 = _v8fmadd(ncrv, xi0, ai0)
                ai0 = _v8fmadd(nciv, xr0, ai0)
                ar1 = _v8fmadd(ncrv, xr1, ar1)
                ar1 = _v8fmadd(civ, xi1, ar1)
                ai1 = _v8fmadd(ncrv, xi1, ai1)
                ai1 = _v8fmadd(nciv, xr1, ai1)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(ComplexF32, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                pr, pi = _crecip_parts(dr, di)
                prv = _v8splat(pr)
                piv = _v8splat(pi)
                nre0 = _v8add(_v8mul(prv, ar0), _v8mul(piv, ai0))
                nim0 = _v8sub(_v8mul(prv, ai0), _v8mul(piv, ar0))
                nre1 = _v8add(_v8mul(prv, ar1), _v8mul(piv, ai1))
                nim1 = _v8sub(_v8mul(prv, ai1), _v8mul(piv, ar1))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
            end
            _v8store!(_padd(srp, i * 16 + 0), ar0)
            _v8store!(_padd(srp, i * 16 + 8), ar1)
            _v8store!(_padd(sip, i * 16 + 0), ai0)
            _v8store!(_padd(sip, i * 16 + 8), ai1)
            i += 1
        end
    else
        i = jb - 1
        while i >= 0
            r = r0 + i
            ar0 = _v8load(_padd(srp, i * 16 + 0))
            ar1 = _v8load(_padd(srp, i * 16 + 8))
            ai0 = _v8load(_padd(sip, i * 16 + 0))
            ai1 = _v8load(_padd(sip, i * 16 + 8))
            j = i + 1
            while j < jb
                coeff = _tri_elem_ptr(ComplexF32, A, lda, r, r0 + j, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                ncrv = _v8splat(-cr)
                civ = _v8splat(ci)
                nciv = _v8splat(-ci)
                xr0 = _v8load(_padd(srp, j * 16 + 0))
                xi0 = _v8load(_padd(sip, j * 16 + 0))
                xr1 = _v8load(_padd(srp, j * 16 + 8))
                xi1 = _v8load(_padd(sip, j * 16 + 8))
                ar0 = _v8fmadd(ncrv, xr0, ar0)
                ar0 = _v8fmadd(civ, xi0, ar0)
                ai0 = _v8fmadd(ncrv, xi0, ai0)
                ai0 = _v8fmadd(nciv, xr0, ai0)
                ar1 = _v8fmadd(ncrv, xr1, ar1)
                ar1 = _v8fmadd(civ, xi1, ar1)
                ai1 = _v8fmadd(ncrv, xi1, ai1)
                ai1 = _v8fmadd(nciv, xr1, ai1)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(ComplexF32, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                pr, pi = _crecip_parts(dr, di)
                prv = _v8splat(pr)
                piv = _v8splat(pi)
                nre0 = _v8add(_v8mul(prv, ar0), _v8mul(piv, ai0))
                nim0 = _v8sub(_v8mul(prv, ai0), _v8mul(piv, ar0))
                nre1 = _v8add(_v8mul(prv, ar1), _v8mul(piv, ai1))
                nim1 = _v8sub(_v8mul(prv, ai1), _v8mul(piv, ar1))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
            end
            _v8store!(_padd(srp, i * 16 + 0), ar0)
            _v8store!(_padd(srp, i * 16 + 8), ar1)
            _v8store!(_padd(sip, i * 16 + 0), ai0)
            _v8store!(_padd(sip, i * 16 + 8), ai1)
            i -= 1
        end
    end
    i = 0
    while i < jb
        i2 = i
        dst = _padd(B, (r0 + i) * ldb + c0)
        for l in 0:(16 - 1)
            re = unsafe_load(srp, i * 16 + l + 1)
            im = unsafe_load(sip, i * 16 + l + 1)
            unsafe_store!(dst, ComplexF32(re, im), l + 1)
        end
        i += 1
    end
    return nothing
end

function _trmm_left_diag_block!(
    ::Type{T},
    A::Ptr{T},
    lda::Int,
    B::Ptr{T},
    ldb::Int,
    r0::Int,
    jb::Int,
    n::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{T},
) where {T}
    if T === Float64
        c0 = 0
        while c0 + 32 <= n
            _trmm_left_diag_f64_chunk!(A, lda, B, ldb, r0, jb, c0, tr, cj, unit, upper)
            c0 += 32
        end
        while c0 + 16 <= n
            _trmm_left_diag_f64_mid!(A, lda, B, ldb, r0, jb, c0, tr, cj, unit, upper)
            c0 += 16
        end
        while c0 + 8 <= n
            _trmm_left_diag_f64_small!(A, lda, B, ldb, r0, jb, c0, tr, cj, unit, upper)
            c0 += 8
        end
        if c0 < n
            _trmm_left_diag_scalar!(
                T, A, lda, _padd(B, c0), ldb, r0, jb, n - c0, tr, cj, unit, upper
            )
        end
    elseif T === Float32
        c0 = 0
        while c0 + 64 <= n
            _trmm_left_diag_f32_chunk!(A, lda, B, ldb, r0, jb, c0, tr, cj, unit, upper)
            c0 += 64
        end
        while c0 + 16 <= n
            _trmm_left_diag_f32_mid!(A, lda, B, ldb, r0, jb, c0, tr, cj, unit, upper)
            c0 += 16
        end
        while c0 + 8 <= n
            _trmm_left_diag_f32_small!(A, lda, B, ldb, r0, jb, c0, tr, cj, unit, upper)
            c0 += 8
        end
        if c0 < n
            _trmm_left_diag_scalar!(
                T, A, lda, _padd(B, c0), ldb, r0, jb, n - c0, tr, cj, unit, upper
            )
        end
    elseif T === ComplexF64
        c0 = 0
        while c0 + 16 <= n
            _trmm_left_diag_cplx_f64_chunk!(
                T, A, lda, B, ldb, r0, jb, c0, tr, cj, unit, upper, scratch
            )
            c0 += 16
        end
        while c0 + 8 <= n
            _trmm_left_diag_cplx_f64_small!(
                T, A, lda, B, ldb, r0, jb, c0, tr, cj, unit, upper, scratch
            )
            c0 += 8
        end
        if c0 < n
            _trmm_left_diag_scalar!(
                T, A, lda, _padd(B, c0), ldb, r0, jb, n - c0, tr, cj, unit, upper
            )
        end
    elseif T === ComplexF32
        c0 = 0
        while c0 + 32 <= n
            _trmm_left_diag_cplx_f32_chunk!(
                T, A, lda, B, ldb, r0, jb, c0, tr, cj, unit, upper, scratch
            )
            c0 += 32
        end
        while c0 + 16 <= n
            _trmm_left_diag_cplx_f32_mid!(
                T, A, lda, B, ldb, r0, jb, c0, tr, cj, unit, upper, scratch
            )
            c0 += 16
        end
        while c0 + 8 <= n
            _trmm_left_diag_cplx_f32_small!(
                T, A, lda, B, ldb, r0, jb, c0, tr, cj, unit, upper, scratch
            )
            c0 += 8
        end
        if c0 < n
            _trmm_left_diag_scalar!(
                T, A, lda, _padd(B, c0), ldb, r0, jb, n - c0, tr, cj, unit, upper
            )
        end
    else
        _trmm_left_diag_scalar!(T, A, lda, B, ldb, r0, jb, n, tr, cj, unit, upper)
    end
    return nothing
end

function _trmm_left_diag_scalar!(
    ::Type{T},
    A::Ptr{T},
    lda::Int,
    B::Ptr{T},
    ldb::Int,
    r0::Int,
    jb::Int,
    n::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
) where {T}
    @inbounds if !upper
        i = jb - 1
        while i >= 0
            r = r0 + i
            brow = _padd(B, r * ldb)
            if !unit
                d = _tri_elem_ptr(T, A, lda, r, r, tr, cj, false)
                _row_scale!(T, brow, d, n)
            end
            for q in 0:(i - 1)
                coeff = _tri_elem_ptr(T, A, lda, r, r0 + q, tr, cj, unit)
                _row_scale_add!(T, brow, _padd(B, (r0 + q) * ldb), coeff, n)
            end
            i -= 1
        end
    else
        for i in 0:(jb - 1)
            r = r0 + i
            brow = _padd(B, r * ldb)
            if !unit
                d = _tri_elem_ptr(T, A, lda, r, r, tr, cj, false)
                _row_scale!(T, brow, d, n)
            end
            for q in (i + 1):(jb - 1)
                coeff = _tri_elem_ptr(T, A, lda, r, r0 + q, tr, cj, unit)
                _row_scale_add!(T, brow, _padd(B, (r0 + q) * ldb), coeff, n)
            end
        end
    end
    return nothing
end

function _trmm_right_diag_block!(
    ::Type{T},
    A::Ptr{T},
    lda::Int,
    B::Ptr{T},
    ldb::Int,
    m::Int,
    c0::Int,
    jb::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
) where {T}
    @inbounds if !upper
        for c in 0:(jb - 1)
            gc = c0 + c
            for r in 0:(m - 1)
                s = zero(T)
                for q in c:(jb - 1)
                    coeff = _tri_elem_ptr(T, A, lda, c0 + q, gc, tr, cj, unit)
                    s = _fmac(unsafe_load(_padd(B, r * ldb + c0), q + 1), coeff, s)
                end
                unsafe_store!(_padd(B, r * ldb + c0), s, c + 1)
            end
        end
    else
        c = jb - 1
        while c >= 0
            gc = c0 + c
            for r in 0:(m - 1)
                s = zero(T)
                for q in 0:c
                    coeff = _tri_elem_ptr(T, A, lda, c0 + q, gc, tr, cj, unit)
                    s = _fmac(unsafe_load(_padd(B, r * ldb + c0), q + 1), coeff, s)
                end
                unsafe_store!(_padd(B, r * ldb + c0), s, c + 1)
            end
            c -= 1
        end
    end
    return nothing
end

@inline function _blk_split(n::Int)
    h0 = n ÷ 2
    (h0 <= NB_TRSM) && return h0
    h = (h0 ÷ NB_TRSM) * NB_TRSM
    return h == 0 ? h0 : h
end

@inline function _trsm_left_diag_f64_chunk!(
    A::Ptr{Float64},
    lda::Int,
    B::Ptr{Float64},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
)
    if !upper
        i = 0
        while i < jb
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(4), _padd(brow, 0))
            a1 = _vload(Val(4), _padd(brow, 4))
            a2 = _vload(Val(4), _padd(brow, 8))
            a3 = _vload(Val(4), _padd(brow, 12))
            a4 = _vload(Val(4), _padd(brow, 16))
            a5 = _vload(Val(4), _padd(brow, 20))
            a6 = _vload(Val(4), _padd(brow, 24))
            a7 = _vload(Val(4), _padd(brow, 28))
            j = 0
            while j < i
                coeff = _tri_elem_ptr(Float64, A, lda, r, r0 + j, tr, cj, unit)
                rowj = _padd(B, (r0 + j) * ldb + c0)
                a0 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 0)), a0)
                a1 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 4)), a1)
                a2 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 8)), a2)
                a3 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 12)), a3)
                a4 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 16)), a4)
                a5 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 20)), a5)
                a6 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 24)), a6)
                a7 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 28)), a7)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(Float64, A, lda, r, r, tr, cj, false)
                a0 = _v4div(a0, d)
                a1 = _v4div(a1, d)
                a2 = _v4div(a2, d)
                a3 = _v4div(a3, d)
                a4 = _v4div(a4, d)
                a5 = _v4div(a5, d)
                a6 = _v4div(a6, d)
                a7 = _v4div(a7, d)
            end
            _vstore!(Val(4), _padd(brow, 0), a0)
            _vstore!(Val(4), _padd(brow, 4), a1)
            _vstore!(Val(4), _padd(brow, 8), a2)
            _vstore!(Val(4), _padd(brow, 12), a3)
            _vstore!(Val(4), _padd(brow, 16), a4)
            _vstore!(Val(4), _padd(brow, 20), a5)
            _vstore!(Val(4), _padd(brow, 24), a6)
            _vstore!(Val(4), _padd(brow, 28), a7)
            i += 1
        end
    else
        i = jb - 1
        while i >= 0
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(4), _padd(brow, 0))
            a1 = _vload(Val(4), _padd(brow, 4))
            a2 = _vload(Val(4), _padd(brow, 8))
            a3 = _vload(Val(4), _padd(brow, 12))
            a4 = _vload(Val(4), _padd(brow, 16))
            a5 = _vload(Val(4), _padd(brow, 20))
            a6 = _vload(Val(4), _padd(brow, 24))
            a7 = _vload(Val(4), _padd(brow, 28))
            j = i + 1
            while j < jb
                coeff = _tri_elem_ptr(Float64, A, lda, r, r0 + j, tr, cj, unit)
                rowj = _padd(B, (r0 + j) * ldb + c0)
                a0 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 0)), a0)
                a1 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 4)), a1)
                a2 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 8)), a2)
                a3 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 12)), a3)
                a4 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 16)), a4)
                a5 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 20)), a5)
                a6 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 24)), a6)
                a7 = _vmuladd(-coeff, _vload(Val(4), _padd(rowj, 28)), a7)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(Float64, A, lda, r, r, tr, cj, false)
                a0 = _v4div(a0, d)
                a1 = _v4div(a1, d)
                a2 = _v4div(a2, d)
                a3 = _v4div(a3, d)
                a4 = _v4div(a4, d)
                a5 = _v4div(a5, d)
                a6 = _v4div(a6, d)
                a7 = _v4div(a7, d)
            end
            _vstore!(Val(4), _padd(brow, 0), a0)
            _vstore!(Val(4), _padd(brow, 4), a1)
            _vstore!(Val(4), _padd(brow, 8), a2)
            _vstore!(Val(4), _padd(brow, 12), a3)
            _vstore!(Val(4), _padd(brow, 16), a4)
            _vstore!(Val(4), _padd(brow, 20), a5)
            _vstore!(Val(4), _padd(brow, 24), a6)
            _vstore!(Val(4), _padd(brow, 28), a7)
            i -= 1
        end
    end
    return nothing
end

@inline function _trsm_left_diag_f32_chunk!(
    A::Ptr{Float32},
    lda::Int,
    B::Ptr{Float32},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
)
    if !upper
        i = 0
        while i < jb
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(8), _padd(brow, 0))
            a1 = _vload(Val(8), _padd(brow, 8))
            a2 = _vload(Val(8), _padd(brow, 16))
            a3 = _vload(Val(8), _padd(brow, 24))
            a4 = _vload(Val(8), _padd(brow, 32))
            a5 = _vload(Val(8), _padd(brow, 40))
            a6 = _vload(Val(8), _padd(brow, 48))
            a7 = _vload(Val(8), _padd(brow, 56))
            j = 0
            while j < i
                coeff = _tri_elem_ptr(Float32, A, lda, r, r0 + j, tr, cj, unit)
                rowj = _padd(B, (r0 + j) * ldb + c0)
                a0 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 0)), a0)
                a1 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 8)), a1)
                a2 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 16)), a2)
                a3 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 24)), a3)
                a4 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 32)), a4)
                a5 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 40)), a5)
                a6 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 48)), a6)
                a7 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 56)), a7)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(Float32, A, lda, r, r, tr, cj, false)
                a0 = _v8div(a0, d)
                a1 = _v8div(a1, d)
                a2 = _v8div(a2, d)
                a3 = _v8div(a3, d)
                a4 = _v8div(a4, d)
                a5 = _v8div(a5, d)
                a6 = _v8div(a6, d)
                a7 = _v8div(a7, d)
            end
            _vstore!(Val(8), _padd(brow, 0), a0)
            _vstore!(Val(8), _padd(brow, 8), a1)
            _vstore!(Val(8), _padd(brow, 16), a2)
            _vstore!(Val(8), _padd(brow, 24), a3)
            _vstore!(Val(8), _padd(brow, 32), a4)
            _vstore!(Val(8), _padd(brow, 40), a5)
            _vstore!(Val(8), _padd(brow, 48), a6)
            _vstore!(Val(8), _padd(brow, 56), a7)
            i += 1
        end
    else
        i = jb - 1
        while i >= 0
            r = r0 + i
            brow = _padd(B, r * ldb + c0)
            a0 = _vload(Val(8), _padd(brow, 0))
            a1 = _vload(Val(8), _padd(brow, 8))
            a2 = _vload(Val(8), _padd(brow, 16))
            a3 = _vload(Val(8), _padd(brow, 24))
            a4 = _vload(Val(8), _padd(brow, 32))
            a5 = _vload(Val(8), _padd(brow, 40))
            a6 = _vload(Val(8), _padd(brow, 48))
            a7 = _vload(Val(8), _padd(brow, 56))
            j = i + 1
            while j < jb
                coeff = _tri_elem_ptr(Float32, A, lda, r, r0 + j, tr, cj, unit)
                rowj = _padd(B, (r0 + j) * ldb + c0)
                a0 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 0)), a0)
                a1 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 8)), a1)
                a2 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 16)), a2)
                a3 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 24)), a3)
                a4 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 32)), a4)
                a5 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 40)), a5)
                a6 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 48)), a6)
                a7 = _vmuladd(-coeff, _vload(Val(8), _padd(rowj, 56)), a7)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(Float32, A, lda, r, r, tr, cj, false)
                a0 = _v8div(a0, d)
                a1 = _v8div(a1, d)
                a2 = _v8div(a2, d)
                a3 = _v8div(a3, d)
                a4 = _v8div(a4, d)
                a5 = _v8div(a5, d)
                a6 = _v8div(a6, d)
                a7 = _v8div(a7, d)
            end
            _vstore!(Val(8), _padd(brow, 0), a0)
            _vstore!(Val(8), _padd(brow, 8), a1)
            _vstore!(Val(8), _padd(brow, 16), a2)
            _vstore!(Val(8), _padd(brow, 24), a3)
            _vstore!(Val(8), _padd(brow, 32), a4)
            _vstore!(Val(8), _padd(brow, 40), a5)
            _vstore!(Val(8), _padd(brow, 48), a6)
            _vstore!(Val(8), _padd(brow, 56), a7)
            i -= 1
        end
    end
    return nothing
end

@inline function _trsm_left_diag_cplx_f64_chunk!(
    ::Type{ComplexF64},
    A::Ptr{ComplexF64},
    lda::Int,
    B::Ptr{ComplexF64},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF64},
)
    R = _real_type(ComplexF64)
    CB = 16
    VW = 4
    srp = _as_realptr(R, scratch)
    sip = _padd(srp, jb * CB)
    i = 0
    while i < jb
        src = _padd(B, (r0 + i) * ldb + c0)
        sre = _padd(srp, i * 16)
        sim = _padd(sip, i * 16)
        for u in 0:(CB ÷ VW - 1)
            _split_cplx4!(_padd(sre, u * 4), _padd(sim, u * 4), _padd(src, u * 4))
        end
        i += 1
    end
    if !upper
        i = 0
        while i < jb
            r = r0 + i
            ar0 = _v4load(_padd(srp, i * 16 + 0))
            ar1 = _v4load(_padd(srp, i * 16 + 4))
            ar2 = _v4load(_padd(srp, i * 16 + 8))
            ar3 = _v4load(_padd(srp, i * 16 + 12))
            ai0 = _v4load(_padd(sip, i * 16 + 0))
            ai1 = _v4load(_padd(sip, i * 16 + 4))
            ai2 = _v4load(_padd(sip, i * 16 + 8))
            ai3 = _v4load(_padd(sip, i * 16 + 12))
            j = 0
            while j < i
                coeff = _tri_elem_ptr(ComplexF64, A, lda, r, r0 + j, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                ncrv = _v4splat(-cr)
                civ = _v4splat(ci)
                nciv = _v4splat(-ci)
                xr0 = _v4load(_padd(srp, j * 16 + 0))
                xi0 = _v4load(_padd(sip, j * 16 + 0))
                xr1 = _v4load(_padd(srp, j * 16 + 4))
                xi1 = _v4load(_padd(sip, j * 16 + 4))
                xr2 = _v4load(_padd(srp, j * 16 + 8))
                xi2 = _v4load(_padd(sip, j * 16 + 8))
                xr3 = _v4load(_padd(srp, j * 16 + 12))
                xi3 = _v4load(_padd(sip, j * 16 + 12))
                ar0 = _v4fmadd(ncrv, xr0, ar0)
                ar0 = _v4fmadd(civ, xi0, ar0)
                ai0 = _v4fmadd(ncrv, xi0, ai0)
                ai0 = _v4fmadd(nciv, xr0, ai0)
                ar1 = _v4fmadd(ncrv, xr1, ar1)
                ar1 = _v4fmadd(civ, xi1, ar1)
                ai1 = _v4fmadd(ncrv, xi1, ai1)
                ai1 = _v4fmadd(nciv, xr1, ai1)
                ar2 = _v4fmadd(ncrv, xr2, ar2)
                ar2 = _v4fmadd(civ, xi2, ar2)
                ai2 = _v4fmadd(ncrv, xi2, ai2)
                ai2 = _v4fmadd(nciv, xr2, ai2)
                ar3 = _v4fmadd(ncrv, xr3, ar3)
                ar3 = _v4fmadd(civ, xi3, ar3)
                ai3 = _v4fmadd(ncrv, xi3, ai3)
                ai3 = _v4fmadd(nciv, xr3, ai3)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(ComplexF64, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                pr, pi = _crecip_parts(dr, di)
                prv = _v4splat(pr)
                piv = _v4splat(pi)
                nre0 = _v4add(_v4mul(prv, ar0), _v4mul(piv, ai0))
                nim0 = _v4sub(_v4mul(prv, ai0), _v4mul(piv, ar0))
                nre1 = _v4add(_v4mul(prv, ar1), _v4mul(piv, ai1))
                nim1 = _v4sub(_v4mul(prv, ai1), _v4mul(piv, ar1))
                nre2 = _v4add(_v4mul(prv, ar2), _v4mul(piv, ai2))
                nim2 = _v4sub(_v4mul(prv, ai2), _v4mul(piv, ar2))
                nre3 = _v4add(_v4mul(prv, ar3), _v4mul(piv, ai3))
                nim3 = _v4sub(_v4mul(prv, ai3), _v4mul(piv, ar3))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
                ar2 = nre2
                ai2 = nim2
                ar3 = nre3
                ai3 = nim3
            end
            _v4store!(_padd(srp, i * 16 + 0), ar0)
            _v4store!(_padd(srp, i * 16 + 4), ar1)
            _v4store!(_padd(srp, i * 16 + 8), ar2)
            _v4store!(_padd(srp, i * 16 + 12), ar3)
            _v4store!(_padd(sip, i * 16 + 0), ai0)
            _v4store!(_padd(sip, i * 16 + 4), ai1)
            _v4store!(_padd(sip, i * 16 + 8), ai2)
            _v4store!(_padd(sip, i * 16 + 12), ai3)
            i += 1
        end
    else
        i = jb - 1
        while i >= 0
            r = r0 + i
            ar0 = _v4load(_padd(srp, i * 16 + 0))
            ar1 = _v4load(_padd(srp, i * 16 + 4))
            ar2 = _v4load(_padd(srp, i * 16 + 8))
            ar3 = _v4load(_padd(srp, i * 16 + 12))
            ai0 = _v4load(_padd(sip, i * 16 + 0))
            ai1 = _v4load(_padd(sip, i * 16 + 4))
            ai2 = _v4load(_padd(sip, i * 16 + 8))
            ai3 = _v4load(_padd(sip, i * 16 + 12))
            j = i + 1
            while j < jb
                coeff = _tri_elem_ptr(ComplexF64, A, lda, r, r0 + j, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                ncrv = _v4splat(-cr)
                civ = _v4splat(ci)
                nciv = _v4splat(-ci)
                xr0 = _v4load(_padd(srp, j * 16 + 0))
                xi0 = _v4load(_padd(sip, j * 16 + 0))
                xr1 = _v4load(_padd(srp, j * 16 + 4))
                xi1 = _v4load(_padd(sip, j * 16 + 4))
                xr2 = _v4load(_padd(srp, j * 16 + 8))
                xi2 = _v4load(_padd(sip, j * 16 + 8))
                xr3 = _v4load(_padd(srp, j * 16 + 12))
                xi3 = _v4load(_padd(sip, j * 16 + 12))
                ar0 = _v4fmadd(ncrv, xr0, ar0)
                ar0 = _v4fmadd(civ, xi0, ar0)
                ai0 = _v4fmadd(ncrv, xi0, ai0)
                ai0 = _v4fmadd(nciv, xr0, ai0)
                ar1 = _v4fmadd(ncrv, xr1, ar1)
                ar1 = _v4fmadd(civ, xi1, ar1)
                ai1 = _v4fmadd(ncrv, xi1, ai1)
                ai1 = _v4fmadd(nciv, xr1, ai1)
                ar2 = _v4fmadd(ncrv, xr2, ar2)
                ar2 = _v4fmadd(civ, xi2, ar2)
                ai2 = _v4fmadd(ncrv, xi2, ai2)
                ai2 = _v4fmadd(nciv, xr2, ai2)
                ar3 = _v4fmadd(ncrv, xr3, ar3)
                ar3 = _v4fmadd(civ, xi3, ar3)
                ai3 = _v4fmadd(ncrv, xi3, ai3)
                ai3 = _v4fmadd(nciv, xr3, ai3)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(ComplexF64, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                pr, pi = _crecip_parts(dr, di)
                prv = _v4splat(pr)
                piv = _v4splat(pi)
                nre0 = _v4add(_v4mul(prv, ar0), _v4mul(piv, ai0))
                nim0 = _v4sub(_v4mul(prv, ai0), _v4mul(piv, ar0))
                nre1 = _v4add(_v4mul(prv, ar1), _v4mul(piv, ai1))
                nim1 = _v4sub(_v4mul(prv, ai1), _v4mul(piv, ar1))
                nre2 = _v4add(_v4mul(prv, ar2), _v4mul(piv, ai2))
                nim2 = _v4sub(_v4mul(prv, ai2), _v4mul(piv, ar2))
                nre3 = _v4add(_v4mul(prv, ar3), _v4mul(piv, ai3))
                nim3 = _v4sub(_v4mul(prv, ai3), _v4mul(piv, ar3))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
                ar2 = nre2
                ai2 = nim2
                ar3 = nre3
                ai3 = nim3
            end
            _v4store!(_padd(srp, i * 16 + 0), ar0)
            _v4store!(_padd(srp, i * 16 + 4), ar1)
            _v4store!(_padd(srp, i * 16 + 8), ar2)
            _v4store!(_padd(srp, i * 16 + 12), ar3)
            _v4store!(_padd(sip, i * 16 + 0), ai0)
            _v4store!(_padd(sip, i * 16 + 4), ai1)
            _v4store!(_padd(sip, i * 16 + 8), ai2)
            _v4store!(_padd(sip, i * 16 + 12), ai3)
            i -= 1
        end
    end
    i = 0
    while i < jb
        dst = _padd(B, (r0 + i) * ldb + c0)
        for l in 0:(16 - 1)
            re = unsafe_load(srp, i * 16 + l + 1)
            im = unsafe_load(sip, i * 16 + l + 1)
            unsafe_store!(dst, ComplexF64(re, im), l + 1)
        end
        i += 1
    end
    return nothing
end

@inline function _trsm_left_diag_cplx_f32_chunk!(
    ::Type{ComplexF32},
    A::Ptr{ComplexF32},
    lda::Int,
    B::Ptr{ComplexF32},
    ldb::Int,
    r0::Int,
    jb::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF32},
)
    R = _real_type(ComplexF32)
    CB = 32
    VW = 8
    srp = _as_realptr(R, scratch)
    sip = _padd(srp, jb * CB)
    i = 0
    while i < jb
        src = _padd(B, (r0 + i) * ldb + c0)
        sre = _padd(srp, i * 32)
        sim = _padd(sip, i * 32)
        for u in 0:(CB ÷ VW - 1)
            _split_cplx8!(_padd(sre, u * 8), _padd(sim, u * 8), _padd(src, u * 8))
        end
        i += 1
    end
    if !upper
        i = 0
        while i < jb
            r = r0 + i
            ar0 = _v8load(_padd(srp, i * 32 + 0))
            ar1 = _v8load(_padd(srp, i * 32 + 8))
            ar2 = _v8load(_padd(srp, i * 32 + 16))
            ar3 = _v8load(_padd(srp, i * 32 + 24))
            ai0 = _v8load(_padd(sip, i * 32 + 0))
            ai1 = _v8load(_padd(sip, i * 32 + 8))
            ai2 = _v8load(_padd(sip, i * 32 + 16))
            ai3 = _v8load(_padd(sip, i * 32 + 24))
            j = 0
            while j < i
                coeff = _tri_elem_ptr(ComplexF32, A, lda, r, r0 + j, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                ncrv = _v8splat(-cr)
                civ = _v8splat(ci)
                nciv = _v8splat(-ci)
                xr0 = _v8load(_padd(srp, j * 32 + 0))
                xi0 = _v8load(_padd(sip, j * 32 + 0))
                xr1 = _v8load(_padd(srp, j * 32 + 8))
                xi1 = _v8load(_padd(sip, j * 32 + 8))
                xr2 = _v8load(_padd(srp, j * 32 + 16))
                xi2 = _v8load(_padd(sip, j * 32 + 16))
                xr3 = _v8load(_padd(srp, j * 32 + 24))
                xi3 = _v8load(_padd(sip, j * 32 + 24))
                ar0 = _v8fmadd(ncrv, xr0, ar0)
                ar0 = _v8fmadd(civ, xi0, ar0)
                ai0 = _v8fmadd(ncrv, xi0, ai0)
                ai0 = _v8fmadd(nciv, xr0, ai0)
                ar1 = _v8fmadd(ncrv, xr1, ar1)
                ar1 = _v8fmadd(civ, xi1, ar1)
                ai1 = _v8fmadd(ncrv, xi1, ai1)
                ai1 = _v8fmadd(nciv, xr1, ai1)
                ar2 = _v8fmadd(ncrv, xr2, ar2)
                ar2 = _v8fmadd(civ, xi2, ar2)
                ai2 = _v8fmadd(ncrv, xi2, ai2)
                ai2 = _v8fmadd(nciv, xr2, ai2)
                ar3 = _v8fmadd(ncrv, xr3, ar3)
                ar3 = _v8fmadd(civ, xi3, ar3)
                ai3 = _v8fmadd(ncrv, xi3, ai3)
                ai3 = _v8fmadd(nciv, xr3, ai3)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(ComplexF32, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                pr, pi = _crecip_parts(dr, di)
                prv = _v8splat(pr)
                piv = _v8splat(pi)
                nre0 = _v8add(_v8mul(prv, ar0), _v8mul(piv, ai0))
                nim0 = _v8sub(_v8mul(prv, ai0), _v8mul(piv, ar0))
                nre1 = _v8add(_v8mul(prv, ar1), _v8mul(piv, ai1))
                nim1 = _v8sub(_v8mul(prv, ai1), _v8mul(piv, ar1))
                nre2 = _v8add(_v8mul(prv, ar2), _v8mul(piv, ai2))
                nim2 = _v8sub(_v8mul(prv, ai2), _v8mul(piv, ar2))
                nre3 = _v8add(_v8mul(prv, ar3), _v8mul(piv, ai3))
                nim3 = _v8sub(_v8mul(prv, ai3), _v8mul(piv, ar3))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
                ar2 = nre2
                ai2 = nim2
                ar3 = nre3
                ai3 = nim3
            end
            _v8store!(_padd(srp, i * 32 + 0), ar0)
            _v8store!(_padd(srp, i * 32 + 8), ar1)
            _v8store!(_padd(srp, i * 32 + 16), ar2)
            _v8store!(_padd(srp, i * 32 + 24), ar3)
            _v8store!(_padd(sip, i * 32 + 0), ai0)
            _v8store!(_padd(sip, i * 32 + 8), ai1)
            _v8store!(_padd(sip, i * 32 + 16), ai2)
            _v8store!(_padd(sip, i * 32 + 24), ai3)
            i += 1
        end
    else
        i = jb - 1
        while i >= 0
            r = r0 + i
            ar0 = _v8load(_padd(srp, i * 32 + 0))
            ar1 = _v8load(_padd(srp, i * 32 + 8))
            ar2 = _v8load(_padd(srp, i * 32 + 16))
            ar3 = _v8load(_padd(srp, i * 32 + 24))
            ai0 = _v8load(_padd(sip, i * 32 + 0))
            ai1 = _v8load(_padd(sip, i * 32 + 8))
            ai2 = _v8load(_padd(sip, i * 32 + 16))
            ai3 = _v8load(_padd(sip, i * 32 + 24))
            j = i + 1
            while j < jb
                coeff = _tri_elem_ptr(ComplexF32, A, lda, r, r0 + j, tr, cj, unit)
                cr = real(coeff)
                ci = imag(coeff)
                ncrv = _v8splat(-cr)
                civ = _v8splat(ci)
                nciv = _v8splat(-ci)
                xr0 = _v8load(_padd(srp, j * 32 + 0))
                xi0 = _v8load(_padd(sip, j * 32 + 0))
                xr1 = _v8load(_padd(srp, j * 32 + 8))
                xi1 = _v8load(_padd(sip, j * 32 + 8))
                xr2 = _v8load(_padd(srp, j * 32 + 16))
                xi2 = _v8load(_padd(sip, j * 32 + 16))
                xr3 = _v8load(_padd(srp, j * 32 + 24))
                xi3 = _v8load(_padd(sip, j * 32 + 24))
                ar0 = _v8fmadd(ncrv, xr0, ar0)
                ar0 = _v8fmadd(civ, xi0, ar0)
                ai0 = _v8fmadd(ncrv, xi0, ai0)
                ai0 = _v8fmadd(nciv, xr0, ai0)
                ar1 = _v8fmadd(ncrv, xr1, ar1)
                ar1 = _v8fmadd(civ, xi1, ar1)
                ai1 = _v8fmadd(ncrv, xi1, ai1)
                ai1 = _v8fmadd(nciv, xr1, ai1)
                ar2 = _v8fmadd(ncrv, xr2, ar2)
                ar2 = _v8fmadd(civ, xi2, ar2)
                ai2 = _v8fmadd(ncrv, xi2, ai2)
                ai2 = _v8fmadd(nciv, xr2, ai2)
                ar3 = _v8fmadd(ncrv, xr3, ar3)
                ar3 = _v8fmadd(civ, xi3, ar3)
                ai3 = _v8fmadd(ncrv, xi3, ai3)
                ai3 = _v8fmadd(nciv, xr3, ai3)
                j += 1
            end
            if !unit
                d = _tri_elem_ptr(ComplexF32, A, lda, r, r, tr, cj, false)
                dr = real(d)
                di = imag(d)
                pr, pi = _crecip_parts(dr, di)
                prv = _v8splat(pr)
                piv = _v8splat(pi)
                nre0 = _v8add(_v8mul(prv, ar0), _v8mul(piv, ai0))
                nim0 = _v8sub(_v8mul(prv, ai0), _v8mul(piv, ar0))
                nre1 = _v8add(_v8mul(prv, ar1), _v8mul(piv, ai1))
                nim1 = _v8sub(_v8mul(prv, ai1), _v8mul(piv, ar1))
                nre2 = _v8add(_v8mul(prv, ar2), _v8mul(piv, ai2))
                nim2 = _v8sub(_v8mul(prv, ai2), _v8mul(piv, ar2))
                nre3 = _v8add(_v8mul(prv, ar3), _v8mul(piv, ai3))
                nim3 = _v8sub(_v8mul(prv, ai3), _v8mul(piv, ar3))
                ar0 = nre0
                ai0 = nim0
                ar1 = nre1
                ai1 = nim1
                ar2 = nre2
                ai2 = nim2
                ar3 = nre3
                ai3 = nim3
            end
            _v8store!(_padd(srp, i * 32 + 0), ar0)
            _v8store!(_padd(srp, i * 32 + 8), ar1)
            _v8store!(_padd(srp, i * 32 + 16), ar2)
            _v8store!(_padd(srp, i * 32 + 24), ar3)
            _v8store!(_padd(sip, i * 32 + 0), ai0)
            _v8store!(_padd(sip, i * 32 + 8), ai1)
            _v8store!(_padd(sip, i * 32 + 16), ai2)
            _v8store!(_padd(sip, i * 32 + 24), ai3)
            i -= 1
        end
    end
    i = 0
    while i < jb
        dst = _padd(B, (r0 + i) * ldb + c0)
        for l in 0:(32 - 1)
            re = unsafe_load(srp, i * 32 + l + 1)
            im = unsafe_load(sip, i * 32 + l + 1)
            unsafe_store!(dst, ComplexF32(re, im), l + 1)
        end
        i += 1
    end
    return nothing
end

function _trsm_left_diag_block!(
    ::Type{T},
    A::Ptr{T},
    lda::Int,
    X::Ptr{T},
    ldx::Int,
    r0::Int,
    jb::Int,
    nrhs::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{T},
) where {T}
    if T === Float64
        c0 = 0
        while c0 + 32 <= nrhs
            _trsm_left_diag_f64_chunk!(A, lda, X, ldx, r0, jb, c0, tr, cj, unit, upper)
            c0 += 32
        end
        while c0 + 16 <= nrhs
            _trsm_left_diag_f64_mid!(A, lda, X, ldx, r0, jb, c0, tr, cj, unit, upper)
            c0 += 16
        end
        while c0 + 8 <= nrhs
            _trsm_left_diag_f64_small!(A, lda, X, ldx, r0, jb, c0, tr, cj, unit, upper)
            c0 += 8
        end
        if c0 < nrhs
            _trsm_left_diag_scalar!(
                T, A, lda, _padd(X, c0), ldx, r0, jb, nrhs - c0, tr, cj, unit, upper
            )
        end
    elseif T === Float32
        c0 = 0
        while c0 + 64 <= nrhs
            _trsm_left_diag_f32_chunk!(A, lda, X, ldx, r0, jb, c0, tr, cj, unit, upper)
            c0 += 64
        end
        while c0 + 16 <= nrhs
            _trsm_left_diag_f32_mid!(A, lda, X, ldx, r0, jb, c0, tr, cj, unit, upper)
            c0 += 16
        end
        while c0 + 8 <= nrhs
            _trsm_left_diag_f32_small!(A, lda, X, ldx, r0, jb, c0, tr, cj, unit, upper)
            c0 += 8
        end
        if c0 < nrhs
            _trsm_left_diag_scalar!(
                T, A, lda, _padd(X, c0), ldx, r0, jb, nrhs - c0, tr, cj, unit, upper
            )
        end
    elseif T === ComplexF64
        c0 = 0
        while c0 + 16 <= nrhs
            _trsm_left_diag_cplx_f64_chunk!(
                T, A, lda, X, ldx, r0, jb, c0, tr, cj, unit, upper, scratch
            )
            c0 += 16
        end
        while c0 + 8 <= nrhs
            _trsm_left_diag_cplx_f64_small!(
                T, A, lda, X, ldx, r0, jb, c0, tr, cj, unit, upper, scratch
            )
            c0 += 8
        end
        if c0 < nrhs
            _trsm_left_diag_scalar!(
                T, A, lda, _padd(X, c0), ldx, r0, jb, nrhs - c0, tr, cj, unit, upper
            )
        end
    elseif T === ComplexF32
        c0 = 0
        while c0 + 32 <= nrhs
            _trsm_left_diag_cplx_f32_chunk!(
                T, A, lda, X, ldx, r0, jb, c0, tr, cj, unit, upper, scratch
            )
            c0 += 32
        end
        while c0 + 16 <= nrhs
            _trsm_left_diag_cplx_f32_mid!(
                T, A, lda, X, ldx, r0, jb, c0, tr, cj, unit, upper, scratch
            )
            c0 += 16
        end
        while c0 + 8 <= nrhs
            _trsm_left_diag_cplx_f32_small!(
                T, A, lda, X, ldx, r0, jb, c0, tr, cj, unit, upper, scratch
            )
            c0 += 8
        end
        if c0 < nrhs
            _trsm_left_diag_scalar!(
                T, A, lda, _padd(X, c0), ldx, r0, jb, nrhs - c0, tr, cj, unit, upper
            )
        end
    else
        _trsm_left_diag_scalar!(T, A, lda, X, ldx, r0, jb, nrhs, tr, cj, unit, upper)
    end
    return nothing
end

function _trsm_left_diag_scalar!(
    ::Type{T},
    A::Ptr{T},
    lda::Int,
    X::Ptr{T},
    ldx::Int,
    r0::Int,
    jb::Int,
    nrhs::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
) where {T}
    @inbounds if !upper
        for i in 0:(jb - 1)
            r = r0 + i
            xrow = _padd(X, r * ldx)
            for j in 0:(i - 1)
                coeff = _tri_elem_ptr(T, A, lda, r, r0 + j, tr, cj, unit)
                _row_scale_sub!(T, xrow, _padd(X, (r0 + j) * ldx), coeff, nrhs)
            end
            if !unit
                d = _tri_elem_ptr(T, A, lda, r, r, tr, cj, false)
                _row_div!(T, xrow, d, nrhs)
            end
        end
    else
        for ii in 0:(jb - 1)
            i = jb - 1 - ii
            r = r0 + i
            xrow = _padd(X, r * ldx)
            for j in (i + 1):(jb - 1)
                coeff = _tri_elem_ptr(T, A, lda, r, r0 + j, tr, cj, unit)
                _row_scale_sub!(T, xrow, _padd(X, (r0 + j) * ldx), coeff, nrhs)
            end
            if !unit
                d = _tri_elem_ptr(T, A, lda, r, r, tr, cj, false)
                _row_div!(T, xrow, d, nrhs)
            end
        end
    end
    return nothing
end

function _trsm_right_diag_real!(
    ::Type{Float64},
    A::Ptr{Float64},
    lda::Int,
    X::Ptr{Float64},
    ldx::Int,
    m::Int,
    c0::Int,
    jb::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{Float64},
)
    VW = 4
    xbuf = scratch
    cbuf = _padd(scratch, jb * VW)
    # Copy the logical triangular diagonal block once into column-major
    # scratch so the inner solves use contiguous, branch-free coefficient loads.
    if !upper
        for cc in 0:(jb - 1)
            colbase = _padd(cbuf, cc * jb)
            if !unit
                raw = unsafe_load(_padd(A, (c0 + cc) * lda + c0 + cc))
                unsafe_store!(colbase, cj ? _cj(raw) : raw, cc + 1)
            end
            for q in (cc + 1):(jb - 1)
                raw = if !tr
                    unsafe_load(_padd(A, (c0 + q) * lda + c0 + cc))
                else
                    unsafe_load(_padd(A, (c0 + cc) * lda + c0 + q))
                end
                unsafe_store!(colbase, cj ? _cj(raw) : raw, q + 1)
            end
        end
    else
        for cc in 0:(jb - 1)
            colbase = _padd(cbuf, cc * jb)
            for q in 0:(cc - 1)
                raw = if !tr
                    unsafe_load(_padd(A, (c0 + q) * lda + c0 + cc))
                else
                    unsafe_load(_padd(A, (c0 + cc) * lda + c0 + q))
                end
                unsafe_store!(colbase, cj ? _cj(raw) : raw, q + 1)
            end
            if !unit
                raw = unsafe_load(_padd(A, (c0 + cc) * lda + c0 + cc))
                unsafe_store!(colbase, cj ? _cj(raw) : raw, cc + 1)
            end
        end
    end
    vzero = _v4splat(zero(Float64))
    r = 0
    while r + VW <= m
        for l in 0:(VW - 1)
            rowptr = _padd(X, (r + l) * ldx + c0)
            for c in 0:(jb - 1)
                unsafe_store!(xbuf, unsafe_load(rowptr, c + 1), c * VW + l + 1)
            end
        end
        if !upper
            cc = jb - 1
            while cc >= 0
                s0 = _v4load(_padd(xbuf, cc * VW))
                s1 = vzero
                s2 = vzero
                s3 = vzero
                colbase = _padd(cbuf, cc * jb)
                q = cc + 1
                qend = jb
                while q + 4 <= qend
                    s0 = _v4fmadd(
                        _v4splat(-unsafe_load(colbase, q + 1)),
                        _v4load(_padd(xbuf, q * VW)),
                        s0,
                    )
                    s1 = _v4fmadd(
                        _v4splat(-unsafe_load(colbase, q + 2)),
                        _v4load(_padd(xbuf, (q + 1) * VW)),
                        s1,
                    )
                    s2 = _v4fmadd(
                        _v4splat(-unsafe_load(colbase, q + 3)),
                        _v4load(_padd(xbuf, (q + 2) * VW)),
                        s2,
                    )
                    s3 = _v4fmadd(
                        _v4splat(-unsafe_load(colbase, q + 4)),
                        _v4load(_padd(xbuf, (q + 3) * VW)),
                        s3,
                    )
                    q += 4
                end
                while q < qend
                    s0 = _v4fmadd(
                        _v4splat(-unsafe_load(colbase, q + 1)),
                        _v4load(_padd(xbuf, q * VW)),
                        s0,
                    )
                    q += 1
                end
                s = _v4add(_v4add(s0, s1), _v4add(s2, s3))
                if !unit
                    d = unsafe_load(colbase, cc + 1)
                    s = _v4div(s, d)
                end
                _v4store!(_padd(xbuf, cc * VW), s)
                cc -= 1
            end
        else
            for cc in 0:(jb - 1)
                s0 = _v4load(_padd(xbuf, cc * VW))
                s1 = vzero
                s2 = vzero
                s3 = vzero
                colbase = _padd(cbuf, cc * jb)
                q = 0
                qend = cc
                while q + 4 <= qend
                    s0 = _v4fmadd(
                        _v4splat(-unsafe_load(colbase, q + 1)),
                        _v4load(_padd(xbuf, q * VW)),
                        s0,
                    )
                    s1 = _v4fmadd(
                        _v4splat(-unsafe_load(colbase, q + 2)),
                        _v4load(_padd(xbuf, (q + 1) * VW)),
                        s1,
                    )
                    s2 = _v4fmadd(
                        _v4splat(-unsafe_load(colbase, q + 3)),
                        _v4load(_padd(xbuf, (q + 2) * VW)),
                        s2,
                    )
                    s3 = _v4fmadd(
                        _v4splat(-unsafe_load(colbase, q + 4)),
                        _v4load(_padd(xbuf, (q + 3) * VW)),
                        s3,
                    )
                    q += 4
                end
                while q < qend
                    s0 = _v4fmadd(
                        _v4splat(-unsafe_load(colbase, q + 1)),
                        _v4load(_padd(xbuf, q * VW)),
                        s0,
                    )
                    q += 1
                end
                s = _v4add(_v4add(s0, s1), _v4add(s2, s3))
                if !unit
                    d = unsafe_load(colbase, cc + 1)
                    s = _v4div(s, d)
                end
                _v4store!(_padd(xbuf, cc * VW), s)
            end
        end
        for l in 0:(VW - 1)
            rowout = _padd(X, (r + l) * ldx + c0)
            for c in 0:(jb - 1)
                unsafe_store!(rowout, unsafe_load(xbuf, c * VW + l + 1), c + 1)
            end
        end
        r += VW
    end
    while r < m
        xrow = _padd(X, r * ldx + c0)
        if !upper
            cc = jb - 1
            while cc >= 0
                s = unsafe_load(xrow, cc + 1)
                q = cc + 1
                while q < jb
                    coeff = _tri_elem_ptr(Float64, A, lda, c0 + q, c0 + cc, tr, cj, unit)
                    s = muladd(-coeff, unsafe_load(xrow, q + 1), s)
                    q += 1
                end
                if !unit
                    d = _tri_elem_ptr(Float64, A, lda, c0 + cc, c0 + cc, tr, cj, false)
                    s = s / d
                end
                unsafe_store!(xrow, s, cc + 1)
                cc -= 1
            end
        else
            for cc in 0:(jb - 1)
                s = unsafe_load(xrow, cc + 1)
                for q in 0:(cc - 1)
                    coeff = _tri_elem_ptr(Float64, A, lda, c0 + q, c0 + cc, tr, cj, unit)
                    s = muladd(-coeff, unsafe_load(xrow, q + 1), s)
                end
                if !unit
                    d = _tri_elem_ptr(Float64, A, lda, c0 + cc, c0 + cc, tr, cj, false)
                    s = s / d
                end
                unsafe_store!(xrow, s, cc + 1)
            end
        end
        r += 1
    end
    return nothing
end

function _trsm_right_diag_real!(
    ::Type{Float32},
    A::Ptr{Float32},
    lda::Int,
    X::Ptr{Float32},
    ldx::Int,
    m::Int,
    c0::Int,
    jb::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{Float32},
)
    VW = 8
    xbuf = scratch
    cbuf = _padd(scratch, jb * VW)
    # Copy the logical triangular diagonal block once into column-major
    # scratch so the inner solves use contiguous, branch-free coefficient loads.
    if !upper
        for cc in 0:(jb - 1)
            colbase = _padd(cbuf, cc * jb)
            if !unit
                raw = unsafe_load(_padd(A, (c0 + cc) * lda + c0 + cc))
                unsafe_store!(colbase, cj ? _cj(raw) : raw, cc + 1)
            end
            for q in (cc + 1):(jb - 1)
                raw = if !tr
                    unsafe_load(_padd(A, (c0 + q) * lda + c0 + cc))
                else
                    unsafe_load(_padd(A, (c0 + cc) * lda + c0 + q))
                end
                unsafe_store!(colbase, cj ? _cj(raw) : raw, q + 1)
            end
        end
    else
        for cc in 0:(jb - 1)
            colbase = _padd(cbuf, cc * jb)
            for q in 0:(cc - 1)
                raw = if !tr
                    unsafe_load(_padd(A, (c0 + q) * lda + c0 + cc))
                else
                    unsafe_load(_padd(A, (c0 + cc) * lda + c0 + q))
                end
                unsafe_store!(colbase, cj ? _cj(raw) : raw, q + 1)
            end
            if !unit
                raw = unsafe_load(_padd(A, (c0 + cc) * lda + c0 + cc))
                unsafe_store!(colbase, cj ? _cj(raw) : raw, cc + 1)
            end
        end
    end
    vzero = _v8splat(zero(Float32))
    r = 0
    while r + VW <= m
        for l in 0:(VW - 1)
            rowptr = _padd(X, (r + l) * ldx + c0)
            for c in 0:(jb - 1)
                unsafe_store!(xbuf, unsafe_load(rowptr, c + 1), c * VW + l + 1)
            end
        end
        if !upper
            cc = jb - 1
            while cc >= 0
                s0 = _v8load(_padd(xbuf, cc * VW))
                s1 = vzero
                s2 = vzero
                s3 = vzero
                colbase = _padd(cbuf, cc * jb)
                q = cc + 1
                qend = jb
                while q + 4 <= qend
                    s0 = _v8fmadd(
                        _v8splat(-unsafe_load(colbase, q + 1)),
                        _v8load(_padd(xbuf, q * VW)),
                        s0,
                    )
                    s1 = _v8fmadd(
                        _v8splat(-unsafe_load(colbase, q + 2)),
                        _v8load(_padd(xbuf, (q + 1) * VW)),
                        s1,
                    )
                    s2 = _v8fmadd(
                        _v8splat(-unsafe_load(colbase, q + 3)),
                        _v8load(_padd(xbuf, (q + 2) * VW)),
                        s2,
                    )
                    s3 = _v8fmadd(
                        _v8splat(-unsafe_load(colbase, q + 4)),
                        _v8load(_padd(xbuf, (q + 3) * VW)),
                        s3,
                    )
                    q += 4
                end
                while q < qend
                    s0 = _v8fmadd(
                        _v8splat(-unsafe_load(colbase, q + 1)),
                        _v8load(_padd(xbuf, q * VW)),
                        s0,
                    )
                    q += 1
                end
                s = _v8add(_v8add(s0, s1), _v8add(s2, s3))
                if !unit
                    d = unsafe_load(colbase, cc + 1)
                    s = _v8div(s, d)
                end
                _v8store!(_padd(xbuf, cc * VW), s)
                cc -= 1
            end
        else
            for cc in 0:(jb - 1)
                s0 = _v8load(_padd(xbuf, cc * VW))
                s1 = vzero
                s2 = vzero
                s3 = vzero
                colbase = _padd(cbuf, cc * jb)
                q = 0
                qend = cc
                while q + 4 <= qend
                    s0 = _v8fmadd(
                        _v8splat(-unsafe_load(colbase, q + 1)),
                        _v8load(_padd(xbuf, q * VW)),
                        s0,
                    )
                    s1 = _v8fmadd(
                        _v8splat(-unsafe_load(colbase, q + 2)),
                        _v8load(_padd(xbuf, (q + 1) * VW)),
                        s1,
                    )
                    s2 = _v8fmadd(
                        _v8splat(-unsafe_load(colbase, q + 3)),
                        _v8load(_padd(xbuf, (q + 2) * VW)),
                        s2,
                    )
                    s3 = _v8fmadd(
                        _v8splat(-unsafe_load(colbase, q + 4)),
                        _v8load(_padd(xbuf, (q + 3) * VW)),
                        s3,
                    )
                    q += 4
                end
                while q < qend
                    s0 = _v8fmadd(
                        _v8splat(-unsafe_load(colbase, q + 1)),
                        _v8load(_padd(xbuf, q * VW)),
                        s0,
                    )
                    q += 1
                end
                s = _v8add(_v8add(s0, s1), _v8add(s2, s3))
                if !unit
                    d = unsafe_load(colbase, cc + 1)
                    s = _v8div(s, d)
                end
                _v8store!(_padd(xbuf, cc * VW), s)
            end
        end
        for l in 0:(VW - 1)
            rowout = _padd(X, (r + l) * ldx + c0)
            for c in 0:(jb - 1)
                unsafe_store!(rowout, unsafe_load(xbuf, c * VW + l + 1), c + 1)
            end
        end
        r += VW
    end
    while r < m
        xrow = _padd(X, r * ldx + c0)
        if !upper
            cc = jb - 1
            while cc >= 0
                s = unsafe_load(xrow, cc + 1)
                q = cc + 1
                while q < jb
                    coeff = _tri_elem_ptr(Float32, A, lda, c0 + q, c0 + cc, tr, cj, unit)
                    s = muladd(-coeff, unsafe_load(xrow, q + 1), s)
                    q += 1
                end
                if !unit
                    d = _tri_elem_ptr(Float32, A, lda, c0 + cc, c0 + cc, tr, cj, false)
                    s = s / d
                end
                unsafe_store!(xrow, s, cc + 1)
                cc -= 1
            end
        else
            for cc in 0:(jb - 1)
                s = unsafe_load(xrow, cc + 1)
                for q in 0:(cc - 1)
                    coeff = _tri_elem_ptr(Float32, A, lda, c0 + q, c0 + cc, tr, cj, unit)
                    s = muladd(-coeff, unsafe_load(xrow, q + 1), s)
                end
                if !unit
                    d = _tri_elem_ptr(Float32, A, lda, c0 + cc, c0 + cc, tr, cj, false)
                    s = s / d
                end
                unsafe_store!(xrow, s, cc + 1)
            end
        end
        r += 1
    end
    return nothing
end

function _trsm_right_diag_cplx!(
    ::Type{ComplexF64},
    A::Ptr{ComplexF64},
    lda::Int,
    X::Ptr{ComplexF64},
    ldx::Int,
    m::Int,
    c0::Int,
    jb::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF64},
)
    R = _real_type(ComplexF64)
    VW = 4
    srp = _as_realptr(R, scratch)
    sip = _padd(srp, jb * VW)
    cbR = _padd(srp, 2 * jb * VW)
    cbI = _padd(cbR, jb * jb)
    if !upper
        for cc in 0:(jb - 1)
            colbase = cc * jb
            if !unit
                raw = unsafe_load(_padd(A, (c0 + cc) * lda + c0 + cc))
                v = cj ? _cj(raw) : raw
                unsafe_store!(cbR, real(v), colbase + cc + 1)
                unsafe_store!(cbI, imag(v), colbase + cc + 1)
            end
            for q in (cc + 1):(jb - 1)
                raw = if !tr
                    unsafe_load(_padd(A, (c0 + q) * lda + c0 + cc))
                else
                    unsafe_load(_padd(A, (c0 + cc) * lda + c0 + q))
                end
                v = cj ? _cj(raw) : raw
                unsafe_store!(cbR, real(v), colbase + q + 1)
                unsafe_store!(cbI, imag(v), colbase + q + 1)
            end
        end
    else
        for cc in 0:(jb - 1)
            colbase = cc * jb
            for q in 0:(cc - 1)
                raw = if !tr
                    unsafe_load(_padd(A, (c0 + q) * lda + c0 + cc))
                else
                    unsafe_load(_padd(A, (c0 + cc) * lda + c0 + q))
                end
                v = cj ? _cj(raw) : raw
                unsafe_store!(cbR, real(v), colbase + q + 1)
                unsafe_store!(cbI, imag(v), colbase + q + 1)
            end
            if !unit
                raw = unsafe_load(_padd(A, (c0 + cc) * lda + c0 + cc))
                v = cj ? _cj(raw) : raw
                unsafe_store!(cbR, real(v), colbase + cc + 1)
                unsafe_store!(cbI, imag(v), colbase + cc + 1)
            end
        end
    end
    vzero = _v4splat(zero(R))
    r = 0
    while r + VW <= m
        for l in 0:(VW - 1)
            rowptr = _padd(X, (r + l) * ldx + c0)
            for c in 0:(jb - 1)
                v = unsafe_load(rowptr, c + 1)
                unsafe_store!(srp, real(v), c * VW + l + 1)
                unsafe_store!(sip, imag(v), c * VW + l + 1)
            end
        end
        if !upper
            cc = jb - 1
            while cc >= 0
                sR0 = _v4load(_padd(srp, cc * VW))
                sI0 = _v4load(_padd(sip, cc * VW))
                sR1 = vzero
                sI1 = vzero
                sR2 = vzero
                sI2 = vzero
                sR3 = vzero
                sI3 = vzero
                colbase = cc * jb
                q = cc + 1
                qend = jb
                while q + 4 <= qend
                    idx0 = colbase + q + 1
                    idx1 = idx0 + 1
                    idx2 = idx0 + 2
                    idx3 = idx0 + 3
                    cr0 = unsafe_load(cbR, idx0)
                    ci0 = unsafe_load(cbI, idx0)
                    cr1 = unsafe_load(cbR, idx1)
                    ci1 = unsafe_load(cbI, idx1)
                    cr2 = unsafe_load(cbR, idx2)
                    ci2 = unsafe_load(cbI, idx2)
                    cr3 = unsafe_load(cbR, idx3)
                    ci3 = unsafe_load(cbI, idx3)
                    qr0 = _v4load(_padd(srp, q * VW))
                    qi0 = _v4load(_padd(sip, q * VW))
                    qr1 = _v4load(_padd(srp, (q + 1) * VW))
                    qi1 = _v4load(_padd(sip, (q + 1) * VW))
                    qr2 = _v4load(_padd(srp, (q + 2) * VW))
                    qi2 = _v4load(_padd(sip, (q + 2) * VW))
                    qr3 = _v4load(_padd(srp, (q + 3) * VW))
                    qi3 = _v4load(_padd(sip, (q + 3) * VW))
                    sR0 = _v4fmadd(_v4splat(-cr0), qr0, sR0)
                    sI0 = _v4fmadd(_v4splat(-cr0), qi0, sI0)
                    sR1 = _v4fmadd(_v4splat(-cr1), qr1, sR1)
                    sI1 = _v4fmadd(_v4splat(-cr1), qi1, sI1)
                    sR2 = _v4fmadd(_v4splat(-cr2), qr2, sR2)
                    sI2 = _v4fmadd(_v4splat(-cr2), qi2, sI2)
                    sR3 = _v4fmadd(_v4splat(-cr3), qr3, sR3)
                    sI3 = _v4fmadd(_v4splat(-cr3), qi3, sI3)
                    sR0 = _v4fmadd(_v4splat(ci0), qi0, sR0)
                    sI0 = _v4fmadd(_v4splat(-ci0), qr0, sI0)
                    sR1 = _v4fmadd(_v4splat(ci1), qi1, sR1)
                    sI1 = _v4fmadd(_v4splat(-ci1), qr1, sI1)
                    sR2 = _v4fmadd(_v4splat(ci2), qi2, sR2)
                    sI2 = _v4fmadd(_v4splat(-ci2), qr2, sI2)
                    sR3 = _v4fmadd(_v4splat(ci3), qi3, sR3)
                    sI3 = _v4fmadd(_v4splat(-ci3), qr3, sI3)
                    q += 4
                end
                while q < qend
                    idx0 = colbase + q + 1
                    cr0 = unsafe_load(cbR, idx0)
                    ci0 = unsafe_load(cbI, idx0)
                    qr0 = _v4load(_padd(srp, q * VW))
                    qi0 = _v4load(_padd(sip, q * VW))
                    sR0 = _v4fmadd(_v4splat(-cr0), qr0, sR0)
                    sI0 = _v4fmadd(_v4splat(-cr0), qi0, sI0)
                    sR0 = _v4fmadd(_v4splat(ci0), qi0, sR0)
                    sI0 = _v4fmadd(_v4splat(-ci0), qr0, sI0)
                    q += 1
                end
                sR = _v4add(_v4add(sR0, sR1), _v4add(sR2, sR3))
                sI = _v4add(_v4add(sI0, sI1), _v4add(sI2, sI3))
                if !unit
                    dr = unsafe_load(cbR, colbase + cc + 1)
                    di = unsafe_load(cbI, colbase + cc + 1)
                    pr, pi = _crecip_parts(dr, di)
                    nR = _v4fmadd(_v4splat(pr), sR, _v4mul(_v4splat(pi), sI))
                    nI = _v4sub(_v4mul(_v4splat(pr), sI), _v4mul(_v4splat(pi), sR))
                    sR = nR
                    sI = nI
                end
                _v4store!(_padd(srp, cc * VW), sR)
                _v4store!(_padd(sip, cc * VW), sI)
                cc -= 1
            end
        else
            for cc in 0:(jb - 1)
                sR0 = _v4load(_padd(srp, cc * VW))
                sI0 = _v4load(_padd(sip, cc * VW))
                sR1 = vzero
                sI1 = vzero
                sR2 = vzero
                sI2 = vzero
                sR3 = vzero
                sI3 = vzero
                colbase = cc * jb
                q = 0
                qend = cc
                while q + 4 <= qend
                    idx0 = colbase + q + 1
                    idx1 = idx0 + 1
                    idx2 = idx0 + 2
                    idx3 = idx0 + 3
                    cr0 = unsafe_load(cbR, idx0)
                    ci0 = unsafe_load(cbI, idx0)
                    cr1 = unsafe_load(cbR, idx1)
                    ci1 = unsafe_load(cbI, idx1)
                    cr2 = unsafe_load(cbR, idx2)
                    ci2 = unsafe_load(cbI, idx2)
                    cr3 = unsafe_load(cbR, idx3)
                    ci3 = unsafe_load(cbI, idx3)
                    qr0 = _v4load(_padd(srp, q * VW))
                    qi0 = _v4load(_padd(sip, q * VW))
                    qr1 = _v4load(_padd(srp, (q + 1) * VW))
                    qi1 = _v4load(_padd(sip, (q + 1) * VW))
                    qr2 = _v4load(_padd(srp, (q + 2) * VW))
                    qi2 = _v4load(_padd(sip, (q + 2) * VW))
                    qr3 = _v4load(_padd(srp, (q + 3) * VW))
                    qi3 = _v4load(_padd(sip, (q + 3) * VW))
                    sR0 = _v4fmadd(_v4splat(-cr0), qr0, sR0)
                    sI0 = _v4fmadd(_v4splat(-cr0), qi0, sI0)
                    sR1 = _v4fmadd(_v4splat(-cr1), qr1, sR1)
                    sI1 = _v4fmadd(_v4splat(-cr1), qi1, sI1)
                    sR2 = _v4fmadd(_v4splat(-cr2), qr2, sR2)
                    sI2 = _v4fmadd(_v4splat(-cr2), qi2, sI2)
                    sR3 = _v4fmadd(_v4splat(-cr3), qr3, sR3)
                    sI3 = _v4fmadd(_v4splat(-cr3), qi3, sI3)
                    sR0 = _v4fmadd(_v4splat(ci0), qi0, sR0)
                    sI0 = _v4fmadd(_v4splat(-ci0), qr0, sI0)
                    sR1 = _v4fmadd(_v4splat(ci1), qi1, sR1)
                    sI1 = _v4fmadd(_v4splat(-ci1), qr1, sI1)
                    sR2 = _v4fmadd(_v4splat(ci2), qi2, sR2)
                    sI2 = _v4fmadd(_v4splat(-ci2), qr2, sI2)
                    sR3 = _v4fmadd(_v4splat(ci3), qi3, sR3)
                    sI3 = _v4fmadd(_v4splat(-ci3), qr3, sI3)
                    q += 4
                end
                while q < qend
                    idx0 = colbase + q + 1
                    cr0 = unsafe_load(cbR, idx0)
                    ci0 = unsafe_load(cbI, idx0)
                    qr0 = _v4load(_padd(srp, q * VW))
                    qi0 = _v4load(_padd(sip, q * VW))
                    sR0 = _v4fmadd(_v4splat(-cr0), qr0, sR0)
                    sI0 = _v4fmadd(_v4splat(-cr0), qi0, sI0)
                    sR0 = _v4fmadd(_v4splat(ci0), qi0, sR0)
                    sI0 = _v4fmadd(_v4splat(-ci0), qr0, sI0)
                    q += 1
                end
                sR = _v4add(_v4add(sR0, sR1), _v4add(sR2, sR3))
                sI = _v4add(_v4add(sI0, sI1), _v4add(sI2, sI3))
                if !unit
                    dr = unsafe_load(cbR, colbase + cc + 1)
                    di = unsafe_load(cbI, colbase + cc + 1)
                    pr, pi = _crecip_parts(dr, di)
                    nR = _v4fmadd(_v4splat(pr), sR, _v4mul(_v4splat(pi), sI))
                    nI = _v4sub(_v4mul(_v4splat(pr), sI), _v4mul(_v4splat(pi), sR))
                    sR = nR
                    sI = nI
                end
                _v4store!(_padd(srp, cc * VW), sR)
                _v4store!(_padd(sip, cc * VW), sI)
            end
        end
        for l in 0:(VW - 1)
            rowout = _padd(X, (r + l) * ldx + c0)
            for c in 0:(jb - 1)
                re = unsafe_load(srp, c * VW + l + 1)
                im = unsafe_load(sip, c * VW + l + 1)
                unsafe_store!(rowout, ComplexF64(re, im), c + 1)
            end
        end
        r += VW
    end
    while r < m
        xrow = _padd(X, r * ldx + c0)
        if !upper
            cc = jb - 1
            while cc >= 0
                s = unsafe_load(xrow, cc + 1)
                q = cc + 1
                while q < jb
                    coeff = _tri_elem_ptr(ComplexF64, A, lda, c0 + q, c0 + cc, tr, cj, unit)
                    s -= coeff * unsafe_load(xrow, q + 1)
                    q += 1
                end
                if !unit
                    d = _tri_elem_ptr(ComplexF64, A, lda, c0 + cc, c0 + cc, tr, cj, false)
                    s /= d
                end
                unsafe_store!(xrow, s, cc + 1)
                cc -= 1
            end
        else
            for cc in 0:(jb - 1)
                s = unsafe_load(xrow, cc + 1)
                for q in 0:(cc - 1)
                    coeff = _tri_elem_ptr(ComplexF64, A, lda, c0 + q, c0 + cc, tr, cj, unit)
                    s -= coeff * unsafe_load(xrow, q + 1)
                end
                if !unit
                    d = _tri_elem_ptr(ComplexF64, A, lda, c0 + cc, c0 + cc, tr, cj, false)
                    s /= d
                end
                unsafe_store!(xrow, s, cc + 1)
            end
        end
        r += 1
    end
    return nothing
end

function _trsm_right_diag_cplx!(
    ::Type{ComplexF32},
    A::Ptr{ComplexF32},
    lda::Int,
    X::Ptr{ComplexF32},
    ldx::Int,
    m::Int,
    c0::Int,
    jb::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF32},
)
    R = _real_type(ComplexF32)
    VW = 8
    srp = _as_realptr(R, scratch)
    sip = _padd(srp, jb * VW)
    cbR = _padd(srp, 2 * jb * VW)
    cbI = _padd(cbR, jb * jb)
    if !upper
        for cc in 0:(jb - 1)
            colbase = cc * jb
            if !unit
                raw = unsafe_load(_padd(A, (c0 + cc) * lda + c0 + cc))
                v = cj ? _cj(raw) : raw
                unsafe_store!(cbR, real(v), colbase + cc + 1)
                unsafe_store!(cbI, imag(v), colbase + cc + 1)
            end
            for q in (cc + 1):(jb - 1)
                raw = if !tr
                    unsafe_load(_padd(A, (c0 + q) * lda + c0 + cc))
                else
                    unsafe_load(_padd(A, (c0 + cc) * lda + c0 + q))
                end
                v = cj ? _cj(raw) : raw
                unsafe_store!(cbR, real(v), colbase + q + 1)
                unsafe_store!(cbI, imag(v), colbase + q + 1)
            end
        end
    else
        for cc in 0:(jb - 1)
            colbase = cc * jb
            for q in 0:(cc - 1)
                raw = if !tr
                    unsafe_load(_padd(A, (c0 + q) * lda + c0 + cc))
                else
                    unsafe_load(_padd(A, (c0 + cc) * lda + c0 + q))
                end
                v = cj ? _cj(raw) : raw
                unsafe_store!(cbR, real(v), colbase + q + 1)
                unsafe_store!(cbI, imag(v), colbase + q + 1)
            end
            if !unit
                raw = unsafe_load(_padd(A, (c0 + cc) * lda + c0 + cc))
                v = cj ? _cj(raw) : raw
                unsafe_store!(cbR, real(v), colbase + cc + 1)
                unsafe_store!(cbI, imag(v), colbase + cc + 1)
            end
        end
    end
    vzero = _v8splat(zero(R))
    r = 0
    while r + VW <= m
        for l in 0:(VW - 1)
            rowptr = _padd(X, (r + l) * ldx + c0)
            for c in 0:(jb - 1)
                v = unsafe_load(rowptr, c + 1)
                unsafe_store!(srp, real(v), c * VW + l + 1)
                unsafe_store!(sip, imag(v), c * VW + l + 1)
            end
        end
        if !upper
            cc = jb - 1
            while cc >= 0
                sR0 = _v8load(_padd(srp, cc * VW))
                sI0 = _v8load(_padd(sip, cc * VW))
                sR1 = vzero
                sI1 = vzero
                sR2 = vzero
                sI2 = vzero
                sR3 = vzero
                sI3 = vzero
                colbase = cc * jb
                q = cc + 1
                qend = jb
                while q + 4 <= qend
                    idx0 = colbase + q + 1
                    idx1 = idx0 + 1
                    idx2 = idx0 + 2
                    idx3 = idx0 + 3
                    cr0 = unsafe_load(cbR, idx0)
                    ci0 = unsafe_load(cbI, idx0)
                    cr1 = unsafe_load(cbR, idx1)
                    ci1 = unsafe_load(cbI, idx1)
                    cr2 = unsafe_load(cbR, idx2)
                    ci2 = unsafe_load(cbI, idx2)
                    cr3 = unsafe_load(cbR, idx3)
                    ci3 = unsafe_load(cbI, idx3)
                    qr0 = _v8load(_padd(srp, q * VW))
                    qi0 = _v8load(_padd(sip, q * VW))
                    qr1 = _v8load(_padd(srp, (q + 1) * VW))
                    qi1 = _v8load(_padd(sip, (q + 1) * VW))
                    qr2 = _v8load(_padd(srp, (q + 2) * VW))
                    qi2 = _v8load(_padd(sip, (q + 2) * VW))
                    qr3 = _v8load(_padd(srp, (q + 3) * VW))
                    qi3 = _v8load(_padd(sip, (q + 3) * VW))
                    sR0 = _v8fmadd(_v8splat(-cr0), qr0, sR0)
                    sI0 = _v8fmadd(_v8splat(-cr0), qi0, sI0)
                    sR1 = _v8fmadd(_v8splat(-cr1), qr1, sR1)
                    sI1 = _v8fmadd(_v8splat(-cr1), qi1, sI1)
                    sR2 = _v8fmadd(_v8splat(-cr2), qr2, sR2)
                    sI2 = _v8fmadd(_v8splat(-cr2), qi2, sI2)
                    sR3 = _v8fmadd(_v8splat(-cr3), qr3, sR3)
                    sI3 = _v8fmadd(_v8splat(-cr3), qi3, sI3)
                    sR0 = _v8fmadd(_v8splat(ci0), qi0, sR0)
                    sI0 = _v8fmadd(_v8splat(-ci0), qr0, sI0)
                    sR1 = _v8fmadd(_v8splat(ci1), qi1, sR1)
                    sI1 = _v8fmadd(_v8splat(-ci1), qr1, sI1)
                    sR2 = _v8fmadd(_v8splat(ci2), qi2, sR2)
                    sI2 = _v8fmadd(_v8splat(-ci2), qr2, sI2)
                    sR3 = _v8fmadd(_v8splat(ci3), qi3, sR3)
                    sI3 = _v8fmadd(_v8splat(-ci3), qr3, sI3)
                    q += 4
                end
                while q < qend
                    idx0 = colbase + q + 1
                    cr0 = unsafe_load(cbR, idx0)
                    ci0 = unsafe_load(cbI, idx0)
                    qr0 = _v8load(_padd(srp, q * VW))
                    qi0 = _v8load(_padd(sip, q * VW))
                    sR0 = _v8fmadd(_v8splat(-cr0), qr0, sR0)
                    sI0 = _v8fmadd(_v8splat(-cr0), qi0, sI0)
                    sR0 = _v8fmadd(_v8splat(ci0), qi0, sR0)
                    sI0 = _v8fmadd(_v8splat(-ci0), qr0, sI0)
                    q += 1
                end
                sR = _v8add(_v8add(sR0, sR1), _v8add(sR2, sR3))
                sI = _v8add(_v8add(sI0, sI1), _v8add(sI2, sI3))
                if !unit
                    dr = unsafe_load(cbR, colbase + cc + 1)
                    di = unsafe_load(cbI, colbase + cc + 1)
                    pr, pi = _crecip_parts(dr, di)
                    nR = _v8fmadd(_v8splat(pr), sR, _v8mul(_v8splat(pi), sI))
                    nI = _v8sub(_v8mul(_v8splat(pr), sI), _v8mul(_v8splat(pi), sR))
                    sR = nR
                    sI = nI
                end
                _v8store!(_padd(srp, cc * VW), sR)
                _v8store!(_padd(sip, cc * VW), sI)
                cc -= 1
            end
        else
            for cc in 0:(jb - 1)
                sR0 = _v8load(_padd(srp, cc * VW))
                sI0 = _v8load(_padd(sip, cc * VW))
                sR1 = vzero
                sI1 = vzero
                sR2 = vzero
                sI2 = vzero
                sR3 = vzero
                sI3 = vzero
                colbase = cc * jb
                q = 0
                qend = cc
                while q + 4 <= qend
                    idx0 = colbase + q + 1
                    idx1 = idx0 + 1
                    idx2 = idx0 + 2
                    idx3 = idx0 + 3
                    cr0 = unsafe_load(cbR, idx0)
                    ci0 = unsafe_load(cbI, idx0)
                    cr1 = unsafe_load(cbR, idx1)
                    ci1 = unsafe_load(cbI, idx1)
                    cr2 = unsafe_load(cbR, idx2)
                    ci2 = unsafe_load(cbI, idx2)
                    cr3 = unsafe_load(cbR, idx3)
                    ci3 = unsafe_load(cbI, idx3)
                    qr0 = _v8load(_padd(srp, q * VW))
                    qi0 = _v8load(_padd(sip, q * VW))
                    qr1 = _v8load(_padd(srp, (q + 1) * VW))
                    qi1 = _v8load(_padd(sip, (q + 1) * VW))
                    qr2 = _v8load(_padd(srp, (q + 2) * VW))
                    qi2 = _v8load(_padd(sip, (q + 2) * VW))
                    qr3 = _v8load(_padd(srp, (q + 3) * VW))
                    qi3 = _v8load(_padd(sip, (q + 3) * VW))
                    sR0 = _v8fmadd(_v8splat(-cr0), qr0, sR0)
                    sI0 = _v8fmadd(_v8splat(-cr0), qi0, sI0)
                    sR1 = _v8fmadd(_v8splat(-cr1), qr1, sR1)
                    sI1 = _v8fmadd(_v8splat(-cr1), qi1, sI1)
                    sR2 = _v8fmadd(_v8splat(-cr2), qr2, sR2)
                    sI2 = _v8fmadd(_v8splat(-cr2), qi2, sI2)
                    sR3 = _v8fmadd(_v8splat(-cr3), qr3, sR3)
                    sI3 = _v8fmadd(_v8splat(-cr3), qi3, sI3)
                    sR0 = _v8fmadd(_v8splat(ci0), qi0, sR0)
                    sI0 = _v8fmadd(_v8splat(-ci0), qr0, sI0)
                    sR1 = _v8fmadd(_v8splat(ci1), qi1, sR1)
                    sI1 = _v8fmadd(_v8splat(-ci1), qr1, sI1)
                    sR2 = _v8fmadd(_v8splat(ci2), qi2, sR2)
                    sI2 = _v8fmadd(_v8splat(-ci2), qr2, sI2)
                    sR3 = _v8fmadd(_v8splat(ci3), qi3, sR3)
                    sI3 = _v8fmadd(_v8splat(-ci3), qr3, sI3)
                    q += 4
                end
                while q < qend
                    idx0 = colbase + q + 1
                    cr0 = unsafe_load(cbR, idx0)
                    ci0 = unsafe_load(cbI, idx0)
                    qr0 = _v8load(_padd(srp, q * VW))
                    qi0 = _v8load(_padd(sip, q * VW))
                    sR0 = _v8fmadd(_v8splat(-cr0), qr0, sR0)
                    sI0 = _v8fmadd(_v8splat(-cr0), qi0, sI0)
                    sR0 = _v8fmadd(_v8splat(ci0), qi0, sR0)
                    sI0 = _v8fmadd(_v8splat(-ci0), qr0, sI0)
                    q += 1
                end
                sR = _v8add(_v8add(sR0, sR1), _v8add(sR2, sR3))
                sI = _v8add(_v8add(sI0, sI1), _v8add(sI2, sI3))
                if !unit
                    dr = unsafe_load(cbR, colbase + cc + 1)
                    di = unsafe_load(cbI, colbase + cc + 1)
                    pr, pi = _crecip_parts(dr, di)
                    nR = _v8fmadd(_v8splat(pr), sR, _v8mul(_v8splat(pi), sI))
                    nI = _v8sub(_v8mul(_v8splat(pr), sI), _v8mul(_v8splat(pi), sR))
                    sR = nR
                    sI = nI
                end
                _v8store!(_padd(srp, cc * VW), sR)
                _v8store!(_padd(sip, cc * VW), sI)
            end
        end
        for l in 0:(VW - 1)
            rowout = _padd(X, (r + l) * ldx + c0)
            for c in 0:(jb - 1)
                re = unsafe_load(srp, c * VW + l + 1)
                im = unsafe_load(sip, c * VW + l + 1)
                unsafe_store!(rowout, ComplexF32(re, im), c + 1)
            end
        end
        r += VW
    end
    while r < m
        xrow = _padd(X, r * ldx + c0)
        if !upper
            cc = jb - 1
            while cc >= 0
                s = unsafe_load(xrow, cc + 1)
                q = cc + 1
                while q < jb
                    coeff = _tri_elem_ptr(ComplexF32, A, lda, c0 + q, c0 + cc, tr, cj, unit)
                    s -= coeff * unsafe_load(xrow, q + 1)
                    q += 1
                end
                if !unit
                    d = _tri_elem_ptr(ComplexF32, A, lda, c0 + cc, c0 + cc, tr, cj, false)
                    s /= d
                end
                unsafe_store!(xrow, s, cc + 1)
                cc -= 1
            end
        else
            for cc in 0:(jb - 1)
                s = unsafe_load(xrow, cc + 1)
                for q in 0:(cc - 1)
                    coeff = _tri_elem_ptr(ComplexF32, A, lda, c0 + q, c0 + cc, tr, cj, unit)
                    s -= coeff * unsafe_load(xrow, q + 1)
                end
                if !unit
                    d = _tri_elem_ptr(ComplexF32, A, lda, c0 + cc, c0 + cc, tr, cj, false)
                    s /= d
                end
                unsafe_store!(xrow, s, cc + 1)
            end
        end
        r += 1
    end
    return nothing
end

function _trsm_right_fixed16_f64!(
    A::Ptr{Float64},
    lda::Int,
    X::Ptr{Float64},
    ldx::Int,
    m::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{Float64},
)
    xbuf = scratch
    cbuf = _padd(scratch, 128)
    invdiag = _padd(scratch, 384)
    for cc in 0:15
        if !upper
            for q in (cc + 1):15
                unsafe_store!(
                    cbuf,
                    _tri_elem_ptr(Float64, A, lda, c0 + q, c0 + cc, tr, cj, false),
                    cc * 16 + q + 1,
                )
            end
        else
            for q in 0:(cc - 1)
                unsafe_store!(
                    cbuf,
                    _tri_elem_ptr(Float64, A, lda, c0 + q, c0 + cc, tr, cj, false),
                    cc * 16 + q + 1,
                )
            end
        end
        id = if unit
            one(Float64)
        else
            d = _tri_elem_ptr(Float64, A, lda, c0 + cc, c0 + cc, tr, cj, false)
            one(Float64) / d
        end
        unsafe_store!(invdiag, id, cc + 1)
    end
    z = _v4splat(zero(Float64))
    r = 0
    while r + 8 <= m
        _transpose4x4_f64!(_padd(X, r * ldx + c0 + 0), ldx * 8, _padd(xbuf, 0), 4 * 8)
        _transpose4x4_f64!(
            _padd(X, (r + 4) * ldx + c0 + 0), ldx * 8, _padd(xbuf, 64), 4 * 8
        )
        _transpose4x4_f64!(_padd(X, r * ldx + c0 + 4), ldx * 8, _padd(xbuf, 16), 4 * 8)
        _transpose4x4_f64!(
            _padd(X, (r + 4) * ldx + c0 + 4), ldx * 8, _padd(xbuf, 80), 4 * 8
        )
        _transpose4x4_f64!(_padd(X, r * ldx + c0 + 8), ldx * 8, _padd(xbuf, 32), 4 * 8)
        _transpose4x4_f64!(
            _padd(X, (r + 4) * ldx + c0 + 8), ldx * 8, _padd(xbuf, 96), 4 * 8
        )
        _transpose4x4_f64!(_padd(X, r * ldx + c0 + 12), ldx * 8, _padd(xbuf, 48), 4 * 8)
        _transpose4x4_f64!(
            _padd(X, (r + 4) * ldx + c0 + 12), ldx * 8, _padd(xbuf, 112), 4 * 8
        )
        if !upper
            s0 = _v4load(_padd(xbuf, 60))
            t0 = _v4load(_padd(xbuf, 124))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 16))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 60), s0)
            _v4store!(_padd(xbuf, 124), t0)
            s0 = _v4load(_padd(xbuf, 56))
            t0 = _v4load(_padd(xbuf, 120))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 240))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t0)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 15))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 56), s0)
            _v4store!(_padd(xbuf, 120), t0)
            s0 = _v4load(_padd(xbuf, 52))
            t0 = _v4load(_padd(xbuf, 116))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 223))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 224))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t1)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 14))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 52), s0)
            _v4store!(_padd(xbuf, 116), t0)
            s0 = _v4load(_padd(xbuf, 48))
            t0 = _v4load(_padd(xbuf, 112))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 206))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 207))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 208))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t2)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 13))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 48), s0)
            _v4store!(_padd(xbuf, 112), t0)
            s0 = _v4load(_padd(xbuf, 44))
            t0 = _v4load(_padd(xbuf, 108))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 189))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 190))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 191))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 192))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t3)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 12))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 44), s0)
            _v4store!(_padd(xbuf, 108), t0)
            s0 = _v4load(_padd(xbuf, 40))
            t0 = _v4load(_padd(xbuf, 104))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 172))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 173))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 174))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 175))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 176))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t0)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 11))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 40), s0)
            _v4store!(_padd(xbuf, 104), t0)
            s0 = _v4load(_padd(xbuf, 36))
            t0 = _v4load(_padd(xbuf, 100))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 155))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 156))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 157))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 158))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 159))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 160))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t1)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 10))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 36), s0)
            _v4store!(_padd(xbuf, 100), t0)
            s0 = _v4load(_padd(xbuf, 32))
            t0 = _v4load(_padd(xbuf, 96))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 138))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 139))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 140))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 141))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 142))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 143))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 144))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t2)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 9))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 32), s0)
            _v4store!(_padd(xbuf, 96), t0)
            s0 = _v4load(_padd(xbuf, 28))
            t0 = _v4load(_padd(xbuf, 92))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 121))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 122))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 123))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 124))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 125))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 126))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 127))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 128))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t3)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 8))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 28), s0)
            _v4store!(_padd(xbuf, 92), t0)
            s0 = _v4load(_padd(xbuf, 24))
            t0 = _v4load(_padd(xbuf, 88))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 104))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 105))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 106))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 107))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 108))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 109))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 110))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 111))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 112))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t0)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 7))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 24), s0)
            _v4store!(_padd(xbuf, 88), t0)
            s0 = _v4load(_padd(xbuf, 20))
            t0 = _v4load(_padd(xbuf, 84))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 87))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 88))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 89))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 90))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 91))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 92))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 93))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 94))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 95))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 96))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t1)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 6))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 20), s0)
            _v4store!(_padd(xbuf, 84), t0)
            s0 = _v4load(_padd(xbuf, 16))
            t0 = _v4load(_padd(xbuf, 80))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 70))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 71))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 72))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 73))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 74))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 75))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 76))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 77))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 78))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 79))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 80))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t2)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 5))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 16), s0)
            _v4store!(_padd(xbuf, 80), t0)
            s0 = _v4load(_padd(xbuf, 12))
            t0 = _v4load(_padd(xbuf, 76))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 53))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 54))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 55))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 56))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 57))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 58))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 59))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 60))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 61))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 62))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 63))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 64))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t3)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 4))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 12), s0)
            _v4store!(_padd(xbuf, 76), t0)
            s0 = _v4load(_padd(xbuf, 8))
            t0 = _v4load(_padd(xbuf, 72))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 36))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 37))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 38))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 39))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 40))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 41))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 42))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 43))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 44))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 45))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 46))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 47))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 48))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t0)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 3))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 8), s0)
            _v4store!(_padd(xbuf, 72), t0)
            s0 = _v4load(_padd(xbuf, 4))
            t0 = _v4load(_padd(xbuf, 68))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 19))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 20))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 21))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 22))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 23))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 24))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 25))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 26))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 27))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 28))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 29))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 30))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 31))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 32))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t1)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 2))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 4), s0)
            _v4store!(_padd(xbuf, 68), t0)
            s0 = _v4load(_padd(xbuf, 0))
            t0 = _v4load(_padd(xbuf, 64))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 2))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 3))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 4))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 5))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 6))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 7))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 8))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 9))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 10))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 11))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 12))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 13))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 14))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 15))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 16))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 60)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 124)), t2)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 1))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 0), s0)
            _v4store!(_padd(xbuf, 64), t0)
        else
            s0 = _v4load(_padd(xbuf, 0))
            t0 = _v4load(_padd(xbuf, 64))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 1))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 0), s0)
            _v4store!(_padd(xbuf, 64), t0)
            s0 = _v4load(_padd(xbuf, 4))
            t0 = _v4load(_padd(xbuf, 68))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 17))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 2))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 4), s0)
            _v4store!(_padd(xbuf, 68), t0)
            s0 = _v4load(_padd(xbuf, 8))
            t0 = _v4load(_padd(xbuf, 72))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 33))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 34))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 3))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 8), s0)
            _v4store!(_padd(xbuf, 72), t0)
            s0 = _v4load(_padd(xbuf, 12))
            t0 = _v4load(_padd(xbuf, 76))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 49))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 50))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 51))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t2)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 4))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 12), s0)
            _v4store!(_padd(xbuf, 76), t0)
            s0 = _v4load(_padd(xbuf, 16))
            t0 = _v4load(_padd(xbuf, 80))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 65))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 66))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 67))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 68))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t3)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 5))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 16), s0)
            _v4store!(_padd(xbuf, 80), t0)
            s0 = _v4load(_padd(xbuf, 20))
            t0 = _v4load(_padd(xbuf, 84))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 81))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 82))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 83))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 84))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 85))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t0)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 6))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 20), s0)
            _v4store!(_padd(xbuf, 84), t0)
            s0 = _v4load(_padd(xbuf, 24))
            t0 = _v4load(_padd(xbuf, 88))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 97))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 98))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 99))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 100))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 101))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 102))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t1)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 7))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 24), s0)
            _v4store!(_padd(xbuf, 88), t0)
            s0 = _v4load(_padd(xbuf, 28))
            t0 = _v4load(_padd(xbuf, 92))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 113))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 114))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 115))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 116))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 117))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 118))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 119))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t2)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 8))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 28), s0)
            _v4store!(_padd(xbuf, 92), t0)
            s0 = _v4load(_padd(xbuf, 32))
            t0 = _v4load(_padd(xbuf, 96))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 129))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 130))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 131))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 132))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 133))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 134))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 135))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 136))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t3)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 9))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 32), s0)
            _v4store!(_padd(xbuf, 96), t0)
            s0 = _v4load(_padd(xbuf, 36))
            t0 = _v4load(_padd(xbuf, 100))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 145))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 146))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 147))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 148))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 149))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 150))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 151))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 152))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 153))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t0)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 10))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 36), s0)
            _v4store!(_padd(xbuf, 100), t0)
            s0 = _v4load(_padd(xbuf, 40))
            t0 = _v4load(_padd(xbuf, 104))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 161))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 162))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 163))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 164))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 165))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 166))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 167))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 168))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 169))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 170))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t1)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 11))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 40), s0)
            _v4store!(_padd(xbuf, 104), t0)
            s0 = _v4load(_padd(xbuf, 44))
            t0 = _v4load(_padd(xbuf, 108))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 177))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 178))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 179))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 180))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 181))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 182))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 183))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 184))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 185))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 186))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 187))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t2)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 12))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 44), s0)
            _v4store!(_padd(xbuf, 108), t0)
            s0 = _v4load(_padd(xbuf, 48))
            t0 = _v4load(_padd(xbuf, 112))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 193))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 194))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 195))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 196))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 197))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 198))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 199))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 200))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 201))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 202))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 203))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 204))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t3)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 13))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 48), s0)
            _v4store!(_padd(xbuf, 112), t0)
            s0 = _v4load(_padd(xbuf, 52))
            t0 = _v4load(_padd(xbuf, 116))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 209))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 210))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 211))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 212))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 213))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 214))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 215))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 216))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 217))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 218))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 219))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 220))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 221))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t0)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 14))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 52), s0)
            _v4store!(_padd(xbuf, 116), t0)
            s0 = _v4load(_padd(xbuf, 56))
            t0 = _v4load(_padd(xbuf, 120))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 225))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 226))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 227))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 228))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 229))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 230))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 231))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 232))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 233))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 234))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 235))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 236))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 237))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 238))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t1)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 15))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 56), s0)
            _v4store!(_padd(xbuf, 120), t0)
            s0 = _v4load(_padd(xbuf, 60))
            t0 = _v4load(_padd(xbuf, 124))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v4splat(-unsafe_load(cbuf, 241))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 0)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 64)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 242))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 4)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 68)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 243))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 8)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 72)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 244))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 12)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 76)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 245))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 16)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 80)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 246))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 20)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 84)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 247))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 24)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 88)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 248))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 28)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 92)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 249))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 32)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 96)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 250))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 36)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 100)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 251))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 40)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 104)), t2)
            cv = _v4splat(-unsafe_load(cbuf, 252))
            s3 = _v4fmadd(cv, _v4load(_padd(xbuf, 44)), s3)
            t3 = _v4fmadd(cv, _v4load(_padd(xbuf, 108)), t3)
            cv = _v4splat(-unsafe_load(cbuf, 253))
            s0 = _v4fmadd(cv, _v4load(_padd(xbuf, 48)), s0)
            t0 = _v4fmadd(cv, _v4load(_padd(xbuf, 112)), t0)
            cv = _v4splat(-unsafe_load(cbuf, 254))
            s1 = _v4fmadd(cv, _v4load(_padd(xbuf, 52)), s1)
            t1 = _v4fmadd(cv, _v4load(_padd(xbuf, 116)), t1)
            cv = _v4splat(-unsafe_load(cbuf, 255))
            s2 = _v4fmadd(cv, _v4load(_padd(xbuf, 56)), s2)
            t2 = _v4fmadd(cv, _v4load(_padd(xbuf, 120)), t2)
            s0 = _v4add(_v4add(s0, s1), _v4add(s2, s3))
            t0 = _v4add(_v4add(t0, t1), _v4add(t2, t3))
            iv = _v4splat(unsafe_load(invdiag, 16))
            s0 = _v4mul(s0, iv)
            t0 = _v4mul(t0, iv)
            _v4store!(_padd(xbuf, 60), s0)
            _v4store!(_padd(xbuf, 124), t0)
        end
        _transpose4x4_f64!(_padd(xbuf, 0), 4 * 8, _padd(X, r * ldx + c0 + 0), ldx * 8)
        _transpose4x4_f64!(
            _padd(xbuf, 64), 4 * 8, _padd(X, (r + 4) * ldx + c0 + 0), ldx * 8
        )
        _transpose4x4_f64!(_padd(xbuf, 16), 4 * 8, _padd(X, r * ldx + c0 + 4), ldx * 8)
        _transpose4x4_f64!(
            _padd(xbuf, 80), 4 * 8, _padd(X, (r + 4) * ldx + c0 + 4), ldx * 8
        )
        _transpose4x4_f64!(_padd(xbuf, 32), 4 * 8, _padd(X, r * ldx + c0 + 8), ldx * 8)
        _transpose4x4_f64!(
            _padd(xbuf, 96), 4 * 8, _padd(X, (r + 4) * ldx + c0 + 8), ldx * 8
        )
        _transpose4x4_f64!(_padd(xbuf, 48), 4 * 8, _padd(X, r * ldx + c0 + 12), ldx * 8)
        _transpose4x4_f64!(
            _padd(xbuf, 112), 4 * 8, _padd(X, (r + 4) * ldx + c0 + 12), ldx * 8
        )
        r += 8
    end
    while r < m
        xrow = _padd(X, r * ldx + c0)
        if !upper
            cc = 15
            while cc >= 0
                s = unsafe_load(xrow, cc + 1)
                q = cc + 1
                while q < 16
                    s -= unsafe_load(cbuf, cc * 16 + q + 1) * unsafe_load(xrow, q + 1)
                    q += 1
                end
                s *= unsafe_load(invdiag, cc + 1)
                unsafe_store!(xrow, s, cc + 1)
                cc -= 1
            end
        else
            for cc in 0:15
                s = unsafe_load(xrow, cc + 1)
                for q in 0:(cc - 1)
                    s -= unsafe_load(cbuf, cc * 16 + q + 1) * unsafe_load(xrow, q + 1)
                end
                s *= unsafe_load(invdiag, cc + 1)
                unsafe_store!(xrow, s, cc + 1)
            end
        end
        r += 1
    end
    return nothing
end

function _trsm_right_fixed16_f32!(
    A::Ptr{Float32},
    lda::Int,
    X::Ptr{Float32},
    ldx::Int,
    m::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{Float32},
)
    xbuf = scratch
    cbuf = _padd(scratch, 256)
    invdiag = _padd(scratch, 512)
    for cc in 0:15
        if !upper
            for q in (cc + 1):15
                unsafe_store!(
                    cbuf,
                    _tri_elem_ptr(Float32, A, lda, c0 + q, c0 + cc, tr, cj, false),
                    cc * 16 + q + 1,
                )
            end
        else
            for q in 0:(cc - 1)
                unsafe_store!(
                    cbuf,
                    _tri_elem_ptr(Float32, A, lda, c0 + q, c0 + cc, tr, cj, false),
                    cc * 16 + q + 1,
                )
            end
        end
        id = if unit
            one(Float32)
        else
            d = _tri_elem_ptr(Float32, A, lda, c0 + cc, c0 + cc, tr, cj, false)
            one(Float32) / d
        end
        unsafe_store!(invdiag, id, cc + 1)
    end
    z = _v8splat(zero(Float32))
    r = 0
    while r + 16 <= m
        _transpose8x8_f32!(_padd(X, r * ldx + c0 + 0), ldx * 4, _padd(xbuf, 0), 8 * 4)
        _transpose8x8_f32!(
            _padd(X, (r + 8) * ldx + c0 + 0), ldx * 4, _padd(xbuf, 128), 8 * 4
        )
        _transpose8x8_f32!(_padd(X, r * ldx + c0 + 8), ldx * 4, _padd(xbuf, 64), 8 * 4)
        _transpose8x8_f32!(
            _padd(X, (r + 8) * ldx + c0 + 8), ldx * 4, _padd(xbuf, 192), 8 * 4
        )
        if !upper
            s0 = _v8load(_padd(xbuf, 120))
            t0 = _v8load(_padd(xbuf, 248))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 16))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 120), s0)
            _v8store!(_padd(xbuf, 248), t0)
            s0 = _v8load(_padd(xbuf, 112))
            t0 = _v8load(_padd(xbuf, 240))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 240))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t0)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 15))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 112), s0)
            _v8store!(_padd(xbuf, 240), t0)
            s0 = _v8load(_padd(xbuf, 104))
            t0 = _v8load(_padd(xbuf, 232))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 223))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 224))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t1)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 14))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 104), s0)
            _v8store!(_padd(xbuf, 232), t0)
            s0 = _v8load(_padd(xbuf, 96))
            t0 = _v8load(_padd(xbuf, 224))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 206))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 207))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 208))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t2)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 13))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 96), s0)
            _v8store!(_padd(xbuf, 224), t0)
            s0 = _v8load(_padd(xbuf, 88))
            t0 = _v8load(_padd(xbuf, 216))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 189))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 190))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 191))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 192))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t3)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 12))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 88), s0)
            _v8store!(_padd(xbuf, 216), t0)
            s0 = _v8load(_padd(xbuf, 80))
            t0 = _v8load(_padd(xbuf, 208))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 172))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 173))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 174))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 175))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 176))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t0)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 11))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 80), s0)
            _v8store!(_padd(xbuf, 208), t0)
            s0 = _v8load(_padd(xbuf, 72))
            t0 = _v8load(_padd(xbuf, 200))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 155))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 156))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 157))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 158))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 159))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 160))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t1)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 10))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 72), s0)
            _v8store!(_padd(xbuf, 200), t0)
            s0 = _v8load(_padd(xbuf, 64))
            t0 = _v8load(_padd(xbuf, 192))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 138))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 139))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 140))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 141))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 142))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 143))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 144))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t2)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 9))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 64), s0)
            _v8store!(_padd(xbuf, 192), t0)
            s0 = _v8load(_padd(xbuf, 56))
            t0 = _v8load(_padd(xbuf, 184))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 121))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 122))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 123))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 124))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 125))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 126))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 127))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 128))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t3)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 8))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 56), s0)
            _v8store!(_padd(xbuf, 184), t0)
            s0 = _v8load(_padd(xbuf, 48))
            t0 = _v8load(_padd(xbuf, 176))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 104))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 105))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 106))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 107))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 108))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 109))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 110))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 111))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 112))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t0)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 7))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 48), s0)
            _v8store!(_padd(xbuf, 176), t0)
            s0 = _v8load(_padd(xbuf, 40))
            t0 = _v8load(_padd(xbuf, 168))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 87))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 88))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 89))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 90))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 91))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 92))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 93))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 94))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 95))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 96))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t1)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 6))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 40), s0)
            _v8store!(_padd(xbuf, 168), t0)
            s0 = _v8load(_padd(xbuf, 32))
            t0 = _v8load(_padd(xbuf, 160))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 70))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 71))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 72))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 73))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 74))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 75))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 76))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 77))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 78))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 79))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 80))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t2)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 5))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 32), s0)
            _v8store!(_padd(xbuf, 160), t0)
            s0 = _v8load(_padd(xbuf, 24))
            t0 = _v8load(_padd(xbuf, 152))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 53))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 54))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 55))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 56))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 57))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 58))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 59))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 60))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 61))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 62))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 63))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 64))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t3)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 4))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 24), s0)
            _v8store!(_padd(xbuf, 152), t0)
            s0 = _v8load(_padd(xbuf, 16))
            t0 = _v8load(_padd(xbuf, 144))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 36))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 37))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 38))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 39))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 40))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 41))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 42))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 43))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 44))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 45))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 46))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 47))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 48))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t0)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 3))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 16), s0)
            _v8store!(_padd(xbuf, 144), t0)
            s0 = _v8load(_padd(xbuf, 8))
            t0 = _v8load(_padd(xbuf, 136))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 19))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 20))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 21))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 22))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 23))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 24))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 25))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 26))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 27))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 28))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 29))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 30))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 31))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 32))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t1)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 2))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 8), s0)
            _v8store!(_padd(xbuf, 136), t0)
            s0 = _v8load(_padd(xbuf, 0))
            t0 = _v8load(_padd(xbuf, 128))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 2))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 3))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 4))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 5))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 6))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 7))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 8))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 9))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 10))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 11))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 12))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 13))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 14))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 15))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 16))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 120)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 248)), t2)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 1))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 0), s0)
            _v8store!(_padd(xbuf, 128), t0)
        else
            s0 = _v8load(_padd(xbuf, 0))
            t0 = _v8load(_padd(xbuf, 128))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 1))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 0), s0)
            _v8store!(_padd(xbuf, 128), t0)
            s0 = _v8load(_padd(xbuf, 8))
            t0 = _v8load(_padd(xbuf, 136))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 17))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 2))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 8), s0)
            _v8store!(_padd(xbuf, 136), t0)
            s0 = _v8load(_padd(xbuf, 16))
            t0 = _v8load(_padd(xbuf, 144))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 33))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 34))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 3))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 16), s0)
            _v8store!(_padd(xbuf, 144), t0)
            s0 = _v8load(_padd(xbuf, 24))
            t0 = _v8load(_padd(xbuf, 152))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 49))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 50))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 51))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t2)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 4))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 24), s0)
            _v8store!(_padd(xbuf, 152), t0)
            s0 = _v8load(_padd(xbuf, 32))
            t0 = _v8load(_padd(xbuf, 160))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 65))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 66))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 67))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 68))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t3)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 5))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 32), s0)
            _v8store!(_padd(xbuf, 160), t0)
            s0 = _v8load(_padd(xbuf, 40))
            t0 = _v8load(_padd(xbuf, 168))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 81))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 82))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 83))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 84))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 85))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t0)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 6))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 40), s0)
            _v8store!(_padd(xbuf, 168), t0)
            s0 = _v8load(_padd(xbuf, 48))
            t0 = _v8load(_padd(xbuf, 176))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 97))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 98))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 99))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 100))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 101))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 102))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t1)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 7))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 48), s0)
            _v8store!(_padd(xbuf, 176), t0)
            s0 = _v8load(_padd(xbuf, 56))
            t0 = _v8load(_padd(xbuf, 184))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 113))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 114))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 115))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 116))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 117))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 118))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 119))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t2)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 8))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 56), s0)
            _v8store!(_padd(xbuf, 184), t0)
            s0 = _v8load(_padd(xbuf, 64))
            t0 = _v8load(_padd(xbuf, 192))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 129))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 130))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 131))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 132))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 133))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 134))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 135))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 136))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t3)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 9))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 64), s0)
            _v8store!(_padd(xbuf, 192), t0)
            s0 = _v8load(_padd(xbuf, 72))
            t0 = _v8load(_padd(xbuf, 200))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 145))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 146))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 147))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 148))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 149))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 150))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 151))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 152))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 153))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t0)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 10))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 72), s0)
            _v8store!(_padd(xbuf, 200), t0)
            s0 = _v8load(_padd(xbuf, 80))
            t0 = _v8load(_padd(xbuf, 208))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 161))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 162))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 163))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 164))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 165))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 166))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 167))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 168))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 169))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 170))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t1)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 11))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 80), s0)
            _v8store!(_padd(xbuf, 208), t0)
            s0 = _v8load(_padd(xbuf, 88))
            t0 = _v8load(_padd(xbuf, 216))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 177))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 178))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 179))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 180))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 181))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 182))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 183))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 184))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 185))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 186))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 187))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t2)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 12))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 88), s0)
            _v8store!(_padd(xbuf, 216), t0)
            s0 = _v8load(_padd(xbuf, 96))
            t0 = _v8load(_padd(xbuf, 224))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 193))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 194))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 195))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 196))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 197))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 198))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 199))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 200))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 201))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 202))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 203))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 204))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t3)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 13))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 96), s0)
            _v8store!(_padd(xbuf, 224), t0)
            s0 = _v8load(_padd(xbuf, 104))
            t0 = _v8load(_padd(xbuf, 232))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 209))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 210))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 211))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 212))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 213))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 214))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 215))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 216))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 217))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 218))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 219))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 220))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 221))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t0)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 14))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 104), s0)
            _v8store!(_padd(xbuf, 232), t0)
            s0 = _v8load(_padd(xbuf, 112))
            t0 = _v8load(_padd(xbuf, 240))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 225))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 226))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 227))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 228))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 229))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 230))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 231))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 232))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 233))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 234))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 235))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 236))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 237))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 238))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t1)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 15))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 112), s0)
            _v8store!(_padd(xbuf, 240), t0)
            s0 = _v8load(_padd(xbuf, 120))
            t0 = _v8load(_padd(xbuf, 248))
            s1 = z
            s2 = z
            s3 = z
            t1 = z
            t2 = z
            t3 = z
            cv = _v8splat(-unsafe_load(cbuf, 241))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 0)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 128)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 242))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 8)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 136)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 243))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 16)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 144)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 244))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 24)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 152)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 245))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 32)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 160)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 246))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 40)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 168)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 247))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 48)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 176)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 248))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 56)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 184)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 249))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 64)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 192)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 250))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 72)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 200)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 251))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 80)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 208)), t2)
            cv = _v8splat(-unsafe_load(cbuf, 252))
            s3 = _v8fmadd(cv, _v8load(_padd(xbuf, 88)), s3)
            t3 = _v8fmadd(cv, _v8load(_padd(xbuf, 216)), t3)
            cv = _v8splat(-unsafe_load(cbuf, 253))
            s0 = _v8fmadd(cv, _v8load(_padd(xbuf, 96)), s0)
            t0 = _v8fmadd(cv, _v8load(_padd(xbuf, 224)), t0)
            cv = _v8splat(-unsafe_load(cbuf, 254))
            s1 = _v8fmadd(cv, _v8load(_padd(xbuf, 104)), s1)
            t1 = _v8fmadd(cv, _v8load(_padd(xbuf, 232)), t1)
            cv = _v8splat(-unsafe_load(cbuf, 255))
            s2 = _v8fmadd(cv, _v8load(_padd(xbuf, 112)), s2)
            t2 = _v8fmadd(cv, _v8load(_padd(xbuf, 240)), t2)
            s0 = _v8add(_v8add(s0, s1), _v8add(s2, s3))
            t0 = _v8add(_v8add(t0, t1), _v8add(t2, t3))
            iv = _v8splat(unsafe_load(invdiag, 16))
            s0 = _v8mul(s0, iv)
            t0 = _v8mul(t0, iv)
            _v8store!(_padd(xbuf, 120), s0)
            _v8store!(_padd(xbuf, 248), t0)
        end
        _transpose8x8_f32!(_padd(xbuf, 0), 8 * 4, _padd(X, r * ldx + c0 + 0), ldx * 4)
        _transpose8x8_f32!(
            _padd(xbuf, 128), 8 * 4, _padd(X, (r + 8) * ldx + c0 + 0), ldx * 4
        )
        _transpose8x8_f32!(_padd(xbuf, 64), 8 * 4, _padd(X, r * ldx + c0 + 8), ldx * 4)
        _transpose8x8_f32!(
            _padd(xbuf, 192), 8 * 4, _padd(X, (r + 8) * ldx + c0 + 8), ldx * 4
        )
        r += 16
    end
    while r < m
        xrow = _padd(X, r * ldx + c0)
        if !upper
            cc = 15
            while cc >= 0
                s = unsafe_load(xrow, cc + 1)
                q = cc + 1
                while q < 16
                    s -= unsafe_load(cbuf, cc * 16 + q + 1) * unsafe_load(xrow, q + 1)
                    q += 1
                end
                s *= unsafe_load(invdiag, cc + 1)
                unsafe_store!(xrow, s, cc + 1)
                cc -= 1
            end
        else
            for cc in 0:15
                s = unsafe_load(xrow, cc + 1)
                for q in 0:(cc - 1)
                    s -= unsafe_load(cbuf, cc * 16 + q + 1) * unsafe_load(xrow, q + 1)
                end
                s *= unsafe_load(invdiag, cc + 1)
                unsafe_store!(xrow, s, cc + 1)
            end
        end
        r += 1
    end
    return nothing
end

function _trsm_right_fixed16_cplx_f64!(
    ::Type{ComplexF64},
    A::Ptr{ComplexF64},
    lda::Int,
    X::Ptr{ComplexF64},
    ldx::Int,
    m::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF64},
)
    R = _real_type(ComplexF64)
    sr = _as_realptr(R, scratch)
    cbR = _padd(sr, 256)
    cbI = _padd(sr, 512)
    invR = _padd(sr, 768)
    invI = _padd(sr, 784)
    for cc in 0:15
        if !upper
            for q in (cc + 1):15
                v = _tri_elem_ptr(ComplexF64, A, lda, c0 + q, c0 + cc, tr, cj, false)
                unsafe_store!(cbR, real(v), cc * 16 + q + 1)
                unsafe_store!(cbI, imag(v), cc * 16 + q + 1)
            end
        else
            for q in 0:(cc - 1)
                v = _tri_elem_ptr(ComplexF64, A, lda, c0 + q, c0 + cc, tr, cj, false)
                unsafe_store!(cbR, real(v), cc * 16 + q + 1)
                unsafe_store!(cbI, imag(v), cc * 16 + q + 1)
            end
        end
        if unit
            unsafe_store!(invR, one(R), cc + 1)
            unsafe_store!(invI, zero(R), cc + 1)
        else
            d = _tri_elem_ptr(ComplexF64, A, lda, c0 + cc, c0 + cc, tr, cj, false)
            pr, pi = _crecip_parts(real(d), imag(d))
            unsafe_store!(invR, pr, cc + 1)
            unsafe_store!(invI, pi, cc + 1)
        end
    end
    r = 0
    while r + 8 <= m
        rowptr = _padd(X, (r + 0) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 0 + c * 4 + 0 + 1)
            unsafe_store!(sr, imag(v), 64 + c * 4 + 0 + 1)
        end
        rowptr = _padd(X, (r + 1) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 0 + c * 4 + 1 + 1)
            unsafe_store!(sr, imag(v), 64 + c * 4 + 1 + 1)
        end
        rowptr = _padd(X, (r + 2) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 0 + c * 4 + 2 + 1)
            unsafe_store!(sr, imag(v), 64 + c * 4 + 2 + 1)
        end
        rowptr = _padd(X, (r + 3) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 0 + c * 4 + 3 + 1)
            unsafe_store!(sr, imag(v), 64 + c * 4 + 3 + 1)
        end
        rowptr = _padd(X, (r + 4) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 128 + c * 4 + 0 + 1)
            unsafe_store!(sr, imag(v), 192 + c * 4 + 0 + 1)
        end
        rowptr = _padd(X, (r + 5) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 128 + c * 4 + 1 + 1)
            unsafe_store!(sr, imag(v), 192 + c * 4 + 1 + 1)
        end
        rowptr = _padd(X, (r + 6) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 128 + c * 4 + 2 + 1)
            unsafe_store!(sr, imag(v), 192 + c * 4 + 2 + 1)
        end
        rowptr = _padd(X, (r + 7) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 128 + c * 4 + 3 + 1)
            unsafe_store!(sr, imag(v), 192 + c * 4 + 3 + 1)
        end
        if !upper
            sRA = _v4load(_padd(sr, 60))
            sIA = _v4load(_padd(sr, 124))
            sRB = _v4load(_padd(sr, 188))
            sIB = _v4load(_padd(sr, 252))
            pr = _v4splat(unsafe_load(invR, 16))
            pi = _v4splat(unsafe_load(invI, 16))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 60), nRA)
            _v4store!(_padd(sr, 124), nIA)
            _v4store!(_padd(sr, 188), nRB)
            _v4store!(_padd(sr, 252), nIB)
            sRA = _v4load(_padd(sr, 56))
            sIA = _v4load(_padd(sr, 120))
            sRB = _v4load(_padd(sr, 184))
            sIB = _v4load(_padd(sr, 248))
            ncv = _v4splat(-unsafe_load(cbR, 240))
            cv = _v4splat(unsafe_load(cbI, 240))
            nicv = _v4splat(-unsafe_load(cbI, 240))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 15))
            pi = _v4splat(unsafe_load(invI, 15))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 56), nRA)
            _v4store!(_padd(sr, 120), nIA)
            _v4store!(_padd(sr, 184), nRB)
            _v4store!(_padd(sr, 248), nIB)
            sRA = _v4load(_padd(sr, 52))
            sIA = _v4load(_padd(sr, 116))
            sRB = _v4load(_padd(sr, 180))
            sIB = _v4load(_padd(sr, 244))
            ncv = _v4splat(-unsafe_load(cbR, 223))
            cv = _v4splat(unsafe_load(cbI, 223))
            nicv = _v4splat(-unsafe_load(cbI, 223))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 224))
            cv = _v4splat(unsafe_load(cbI, 224))
            nicv = _v4splat(-unsafe_load(cbI, 224))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 14))
            pi = _v4splat(unsafe_load(invI, 14))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 52), nRA)
            _v4store!(_padd(sr, 116), nIA)
            _v4store!(_padd(sr, 180), nRB)
            _v4store!(_padd(sr, 244), nIB)
            sRA = _v4load(_padd(sr, 48))
            sIA = _v4load(_padd(sr, 112))
            sRB = _v4load(_padd(sr, 176))
            sIB = _v4load(_padd(sr, 240))
            ncv = _v4splat(-unsafe_load(cbR, 206))
            cv = _v4splat(unsafe_load(cbI, 206))
            nicv = _v4splat(-unsafe_load(cbI, 206))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 207))
            cv = _v4splat(unsafe_load(cbI, 207))
            nicv = _v4splat(-unsafe_load(cbI, 207))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 208))
            cv = _v4splat(unsafe_load(cbI, 208))
            nicv = _v4splat(-unsafe_load(cbI, 208))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 13))
            pi = _v4splat(unsafe_load(invI, 13))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 48), nRA)
            _v4store!(_padd(sr, 112), nIA)
            _v4store!(_padd(sr, 176), nRB)
            _v4store!(_padd(sr, 240), nIB)
            sRA = _v4load(_padd(sr, 44))
            sIA = _v4load(_padd(sr, 108))
            sRB = _v4load(_padd(sr, 172))
            sIB = _v4load(_padd(sr, 236))
            ncv = _v4splat(-unsafe_load(cbR, 189))
            cv = _v4splat(unsafe_load(cbI, 189))
            nicv = _v4splat(-unsafe_load(cbI, 189))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 190))
            cv = _v4splat(unsafe_load(cbI, 190))
            nicv = _v4splat(-unsafe_load(cbI, 190))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 191))
            cv = _v4splat(unsafe_load(cbI, 191))
            nicv = _v4splat(-unsafe_load(cbI, 191))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 192))
            cv = _v4splat(unsafe_load(cbI, 192))
            nicv = _v4splat(-unsafe_load(cbI, 192))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 12))
            pi = _v4splat(unsafe_load(invI, 12))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 44), nRA)
            _v4store!(_padd(sr, 108), nIA)
            _v4store!(_padd(sr, 172), nRB)
            _v4store!(_padd(sr, 236), nIB)
            sRA = _v4load(_padd(sr, 40))
            sIA = _v4load(_padd(sr, 104))
            sRB = _v4load(_padd(sr, 168))
            sIB = _v4load(_padd(sr, 232))
            ncv = _v4splat(-unsafe_load(cbR, 172))
            cv = _v4splat(unsafe_load(cbI, 172))
            nicv = _v4splat(-unsafe_load(cbI, 172))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 173))
            cv = _v4splat(unsafe_load(cbI, 173))
            nicv = _v4splat(-unsafe_load(cbI, 173))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 174))
            cv = _v4splat(unsafe_load(cbI, 174))
            nicv = _v4splat(-unsafe_load(cbI, 174))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 175))
            cv = _v4splat(unsafe_load(cbI, 175))
            nicv = _v4splat(-unsafe_load(cbI, 175))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 176))
            cv = _v4splat(unsafe_load(cbI, 176))
            nicv = _v4splat(-unsafe_load(cbI, 176))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 11))
            pi = _v4splat(unsafe_load(invI, 11))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 40), nRA)
            _v4store!(_padd(sr, 104), nIA)
            _v4store!(_padd(sr, 168), nRB)
            _v4store!(_padd(sr, 232), nIB)
            sRA = _v4load(_padd(sr, 36))
            sIA = _v4load(_padd(sr, 100))
            sRB = _v4load(_padd(sr, 164))
            sIB = _v4load(_padd(sr, 228))
            ncv = _v4splat(-unsafe_load(cbR, 155))
            cv = _v4splat(unsafe_load(cbI, 155))
            nicv = _v4splat(-unsafe_load(cbI, 155))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 156))
            cv = _v4splat(unsafe_load(cbI, 156))
            nicv = _v4splat(-unsafe_load(cbI, 156))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 157))
            cv = _v4splat(unsafe_load(cbI, 157))
            nicv = _v4splat(-unsafe_load(cbI, 157))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 158))
            cv = _v4splat(unsafe_load(cbI, 158))
            nicv = _v4splat(-unsafe_load(cbI, 158))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 159))
            cv = _v4splat(unsafe_load(cbI, 159))
            nicv = _v4splat(-unsafe_load(cbI, 159))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 160))
            cv = _v4splat(unsafe_load(cbI, 160))
            nicv = _v4splat(-unsafe_load(cbI, 160))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 10))
            pi = _v4splat(unsafe_load(invI, 10))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 36), nRA)
            _v4store!(_padd(sr, 100), nIA)
            _v4store!(_padd(sr, 164), nRB)
            _v4store!(_padd(sr, 228), nIB)
            sRA = _v4load(_padd(sr, 32))
            sIA = _v4load(_padd(sr, 96))
            sRB = _v4load(_padd(sr, 160))
            sIB = _v4load(_padd(sr, 224))
            ncv = _v4splat(-unsafe_load(cbR, 138))
            cv = _v4splat(unsafe_load(cbI, 138))
            nicv = _v4splat(-unsafe_load(cbI, 138))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 139))
            cv = _v4splat(unsafe_load(cbI, 139))
            nicv = _v4splat(-unsafe_load(cbI, 139))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 140))
            cv = _v4splat(unsafe_load(cbI, 140))
            nicv = _v4splat(-unsafe_load(cbI, 140))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 141))
            cv = _v4splat(unsafe_load(cbI, 141))
            nicv = _v4splat(-unsafe_load(cbI, 141))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 142))
            cv = _v4splat(unsafe_load(cbI, 142))
            nicv = _v4splat(-unsafe_load(cbI, 142))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 143))
            cv = _v4splat(unsafe_load(cbI, 143))
            nicv = _v4splat(-unsafe_load(cbI, 143))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 144))
            cv = _v4splat(unsafe_load(cbI, 144))
            nicv = _v4splat(-unsafe_load(cbI, 144))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 9))
            pi = _v4splat(unsafe_load(invI, 9))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 32), nRA)
            _v4store!(_padd(sr, 96), nIA)
            _v4store!(_padd(sr, 160), nRB)
            _v4store!(_padd(sr, 224), nIB)
            sRA = _v4load(_padd(sr, 28))
            sIA = _v4load(_padd(sr, 92))
            sRB = _v4load(_padd(sr, 156))
            sIB = _v4load(_padd(sr, 220))
            ncv = _v4splat(-unsafe_load(cbR, 121))
            cv = _v4splat(unsafe_load(cbI, 121))
            nicv = _v4splat(-unsafe_load(cbI, 121))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 122))
            cv = _v4splat(unsafe_load(cbI, 122))
            nicv = _v4splat(-unsafe_load(cbI, 122))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 123))
            cv = _v4splat(unsafe_load(cbI, 123))
            nicv = _v4splat(-unsafe_load(cbI, 123))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 124))
            cv = _v4splat(unsafe_load(cbI, 124))
            nicv = _v4splat(-unsafe_load(cbI, 124))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 125))
            cv = _v4splat(unsafe_load(cbI, 125))
            nicv = _v4splat(-unsafe_load(cbI, 125))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 126))
            cv = _v4splat(unsafe_load(cbI, 126))
            nicv = _v4splat(-unsafe_load(cbI, 126))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 127))
            cv = _v4splat(unsafe_load(cbI, 127))
            nicv = _v4splat(-unsafe_load(cbI, 127))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 128))
            cv = _v4splat(unsafe_load(cbI, 128))
            nicv = _v4splat(-unsafe_load(cbI, 128))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 8))
            pi = _v4splat(unsafe_load(invI, 8))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 28), nRA)
            _v4store!(_padd(sr, 92), nIA)
            _v4store!(_padd(sr, 156), nRB)
            _v4store!(_padd(sr, 220), nIB)
            sRA = _v4load(_padd(sr, 24))
            sIA = _v4load(_padd(sr, 88))
            sRB = _v4load(_padd(sr, 152))
            sIB = _v4load(_padd(sr, 216))
            ncv = _v4splat(-unsafe_load(cbR, 104))
            cv = _v4splat(unsafe_load(cbI, 104))
            nicv = _v4splat(-unsafe_load(cbI, 104))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 105))
            cv = _v4splat(unsafe_load(cbI, 105))
            nicv = _v4splat(-unsafe_load(cbI, 105))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 106))
            cv = _v4splat(unsafe_load(cbI, 106))
            nicv = _v4splat(-unsafe_load(cbI, 106))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 107))
            cv = _v4splat(unsafe_load(cbI, 107))
            nicv = _v4splat(-unsafe_load(cbI, 107))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 108))
            cv = _v4splat(unsafe_load(cbI, 108))
            nicv = _v4splat(-unsafe_load(cbI, 108))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 109))
            cv = _v4splat(unsafe_load(cbI, 109))
            nicv = _v4splat(-unsafe_load(cbI, 109))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 110))
            cv = _v4splat(unsafe_load(cbI, 110))
            nicv = _v4splat(-unsafe_load(cbI, 110))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 111))
            cv = _v4splat(unsafe_load(cbI, 111))
            nicv = _v4splat(-unsafe_load(cbI, 111))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 112))
            cv = _v4splat(unsafe_load(cbI, 112))
            nicv = _v4splat(-unsafe_load(cbI, 112))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 7))
            pi = _v4splat(unsafe_load(invI, 7))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 24), nRA)
            _v4store!(_padd(sr, 88), nIA)
            _v4store!(_padd(sr, 152), nRB)
            _v4store!(_padd(sr, 216), nIB)
            sRA = _v4load(_padd(sr, 20))
            sIA = _v4load(_padd(sr, 84))
            sRB = _v4load(_padd(sr, 148))
            sIB = _v4load(_padd(sr, 212))
            ncv = _v4splat(-unsafe_load(cbR, 87))
            cv = _v4splat(unsafe_load(cbI, 87))
            nicv = _v4splat(-unsafe_load(cbI, 87))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 88))
            cv = _v4splat(unsafe_load(cbI, 88))
            nicv = _v4splat(-unsafe_load(cbI, 88))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 89))
            cv = _v4splat(unsafe_load(cbI, 89))
            nicv = _v4splat(-unsafe_load(cbI, 89))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 90))
            cv = _v4splat(unsafe_load(cbI, 90))
            nicv = _v4splat(-unsafe_load(cbI, 90))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 91))
            cv = _v4splat(unsafe_load(cbI, 91))
            nicv = _v4splat(-unsafe_load(cbI, 91))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 92))
            cv = _v4splat(unsafe_load(cbI, 92))
            nicv = _v4splat(-unsafe_load(cbI, 92))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 93))
            cv = _v4splat(unsafe_load(cbI, 93))
            nicv = _v4splat(-unsafe_load(cbI, 93))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 94))
            cv = _v4splat(unsafe_load(cbI, 94))
            nicv = _v4splat(-unsafe_load(cbI, 94))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 95))
            cv = _v4splat(unsafe_load(cbI, 95))
            nicv = _v4splat(-unsafe_load(cbI, 95))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 96))
            cv = _v4splat(unsafe_load(cbI, 96))
            nicv = _v4splat(-unsafe_load(cbI, 96))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 6))
            pi = _v4splat(unsafe_load(invI, 6))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 20), nRA)
            _v4store!(_padd(sr, 84), nIA)
            _v4store!(_padd(sr, 148), nRB)
            _v4store!(_padd(sr, 212), nIB)
            sRA = _v4load(_padd(sr, 16))
            sIA = _v4load(_padd(sr, 80))
            sRB = _v4load(_padd(sr, 144))
            sIB = _v4load(_padd(sr, 208))
            ncv = _v4splat(-unsafe_load(cbR, 70))
            cv = _v4splat(unsafe_load(cbI, 70))
            nicv = _v4splat(-unsafe_load(cbI, 70))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 71))
            cv = _v4splat(unsafe_load(cbI, 71))
            nicv = _v4splat(-unsafe_load(cbI, 71))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 72))
            cv = _v4splat(unsafe_load(cbI, 72))
            nicv = _v4splat(-unsafe_load(cbI, 72))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 73))
            cv = _v4splat(unsafe_load(cbI, 73))
            nicv = _v4splat(-unsafe_load(cbI, 73))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 74))
            cv = _v4splat(unsafe_load(cbI, 74))
            nicv = _v4splat(-unsafe_load(cbI, 74))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 75))
            cv = _v4splat(unsafe_load(cbI, 75))
            nicv = _v4splat(-unsafe_load(cbI, 75))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 76))
            cv = _v4splat(unsafe_load(cbI, 76))
            nicv = _v4splat(-unsafe_load(cbI, 76))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 77))
            cv = _v4splat(unsafe_load(cbI, 77))
            nicv = _v4splat(-unsafe_load(cbI, 77))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 78))
            cv = _v4splat(unsafe_load(cbI, 78))
            nicv = _v4splat(-unsafe_load(cbI, 78))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 79))
            cv = _v4splat(unsafe_load(cbI, 79))
            nicv = _v4splat(-unsafe_load(cbI, 79))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 80))
            cv = _v4splat(unsafe_load(cbI, 80))
            nicv = _v4splat(-unsafe_load(cbI, 80))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 5))
            pi = _v4splat(unsafe_load(invI, 5))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 16), nRA)
            _v4store!(_padd(sr, 80), nIA)
            _v4store!(_padd(sr, 144), nRB)
            _v4store!(_padd(sr, 208), nIB)
            sRA = _v4load(_padd(sr, 12))
            sIA = _v4load(_padd(sr, 76))
            sRB = _v4load(_padd(sr, 140))
            sIB = _v4load(_padd(sr, 204))
            ncv = _v4splat(-unsafe_load(cbR, 53))
            cv = _v4splat(unsafe_load(cbI, 53))
            nicv = _v4splat(-unsafe_load(cbI, 53))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 54))
            cv = _v4splat(unsafe_load(cbI, 54))
            nicv = _v4splat(-unsafe_load(cbI, 54))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 55))
            cv = _v4splat(unsafe_load(cbI, 55))
            nicv = _v4splat(-unsafe_load(cbI, 55))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 56))
            cv = _v4splat(unsafe_load(cbI, 56))
            nicv = _v4splat(-unsafe_load(cbI, 56))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 57))
            cv = _v4splat(unsafe_load(cbI, 57))
            nicv = _v4splat(-unsafe_load(cbI, 57))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 58))
            cv = _v4splat(unsafe_load(cbI, 58))
            nicv = _v4splat(-unsafe_load(cbI, 58))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 59))
            cv = _v4splat(unsafe_load(cbI, 59))
            nicv = _v4splat(-unsafe_load(cbI, 59))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 60))
            cv = _v4splat(unsafe_load(cbI, 60))
            nicv = _v4splat(-unsafe_load(cbI, 60))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 61))
            cv = _v4splat(unsafe_load(cbI, 61))
            nicv = _v4splat(-unsafe_load(cbI, 61))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 62))
            cv = _v4splat(unsafe_load(cbI, 62))
            nicv = _v4splat(-unsafe_load(cbI, 62))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 63))
            cv = _v4splat(unsafe_load(cbI, 63))
            nicv = _v4splat(-unsafe_load(cbI, 63))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 64))
            cv = _v4splat(unsafe_load(cbI, 64))
            nicv = _v4splat(-unsafe_load(cbI, 64))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 4))
            pi = _v4splat(unsafe_load(invI, 4))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 12), nRA)
            _v4store!(_padd(sr, 76), nIA)
            _v4store!(_padd(sr, 140), nRB)
            _v4store!(_padd(sr, 204), nIB)
            sRA = _v4load(_padd(sr, 8))
            sIA = _v4load(_padd(sr, 72))
            sRB = _v4load(_padd(sr, 136))
            sIB = _v4load(_padd(sr, 200))
            ncv = _v4splat(-unsafe_load(cbR, 36))
            cv = _v4splat(unsafe_load(cbI, 36))
            nicv = _v4splat(-unsafe_load(cbI, 36))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 37))
            cv = _v4splat(unsafe_load(cbI, 37))
            nicv = _v4splat(-unsafe_load(cbI, 37))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 38))
            cv = _v4splat(unsafe_load(cbI, 38))
            nicv = _v4splat(-unsafe_load(cbI, 38))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 39))
            cv = _v4splat(unsafe_load(cbI, 39))
            nicv = _v4splat(-unsafe_load(cbI, 39))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 40))
            cv = _v4splat(unsafe_load(cbI, 40))
            nicv = _v4splat(-unsafe_load(cbI, 40))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 41))
            cv = _v4splat(unsafe_load(cbI, 41))
            nicv = _v4splat(-unsafe_load(cbI, 41))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 42))
            cv = _v4splat(unsafe_load(cbI, 42))
            nicv = _v4splat(-unsafe_load(cbI, 42))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 43))
            cv = _v4splat(unsafe_load(cbI, 43))
            nicv = _v4splat(-unsafe_load(cbI, 43))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 44))
            cv = _v4splat(unsafe_load(cbI, 44))
            nicv = _v4splat(-unsafe_load(cbI, 44))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 45))
            cv = _v4splat(unsafe_load(cbI, 45))
            nicv = _v4splat(-unsafe_load(cbI, 45))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 46))
            cv = _v4splat(unsafe_load(cbI, 46))
            nicv = _v4splat(-unsafe_load(cbI, 46))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 47))
            cv = _v4splat(unsafe_load(cbI, 47))
            nicv = _v4splat(-unsafe_load(cbI, 47))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 48))
            cv = _v4splat(unsafe_load(cbI, 48))
            nicv = _v4splat(-unsafe_load(cbI, 48))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 3))
            pi = _v4splat(unsafe_load(invI, 3))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 8), nRA)
            _v4store!(_padd(sr, 72), nIA)
            _v4store!(_padd(sr, 136), nRB)
            _v4store!(_padd(sr, 200), nIB)
            sRA = _v4load(_padd(sr, 4))
            sIA = _v4load(_padd(sr, 68))
            sRB = _v4load(_padd(sr, 132))
            sIB = _v4load(_padd(sr, 196))
            ncv = _v4splat(-unsafe_load(cbR, 19))
            cv = _v4splat(unsafe_load(cbI, 19))
            nicv = _v4splat(-unsafe_load(cbI, 19))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 20))
            cv = _v4splat(unsafe_load(cbI, 20))
            nicv = _v4splat(-unsafe_load(cbI, 20))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 21))
            cv = _v4splat(unsafe_load(cbI, 21))
            nicv = _v4splat(-unsafe_load(cbI, 21))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 22))
            cv = _v4splat(unsafe_load(cbI, 22))
            nicv = _v4splat(-unsafe_load(cbI, 22))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 23))
            cv = _v4splat(unsafe_load(cbI, 23))
            nicv = _v4splat(-unsafe_load(cbI, 23))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 24))
            cv = _v4splat(unsafe_load(cbI, 24))
            nicv = _v4splat(-unsafe_load(cbI, 24))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 25))
            cv = _v4splat(unsafe_load(cbI, 25))
            nicv = _v4splat(-unsafe_load(cbI, 25))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 26))
            cv = _v4splat(unsafe_load(cbI, 26))
            nicv = _v4splat(-unsafe_load(cbI, 26))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 27))
            cv = _v4splat(unsafe_load(cbI, 27))
            nicv = _v4splat(-unsafe_load(cbI, 27))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 28))
            cv = _v4splat(unsafe_load(cbI, 28))
            nicv = _v4splat(-unsafe_load(cbI, 28))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 29))
            cv = _v4splat(unsafe_load(cbI, 29))
            nicv = _v4splat(-unsafe_load(cbI, 29))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 30))
            cv = _v4splat(unsafe_load(cbI, 30))
            nicv = _v4splat(-unsafe_load(cbI, 30))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 31))
            cv = _v4splat(unsafe_load(cbI, 31))
            nicv = _v4splat(-unsafe_load(cbI, 31))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 32))
            cv = _v4splat(unsafe_load(cbI, 32))
            nicv = _v4splat(-unsafe_load(cbI, 32))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 2))
            pi = _v4splat(unsafe_load(invI, 2))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 4), nRA)
            _v4store!(_padd(sr, 68), nIA)
            _v4store!(_padd(sr, 132), nRB)
            _v4store!(_padd(sr, 196), nIB)
            sRA = _v4load(_padd(sr, 0))
            sIA = _v4load(_padd(sr, 64))
            sRB = _v4load(_padd(sr, 128))
            sIB = _v4load(_padd(sr, 192))
            ncv = _v4splat(-unsafe_load(cbR, 2))
            cv = _v4splat(unsafe_load(cbI, 2))
            nicv = _v4splat(-unsafe_load(cbI, 2))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 3))
            cv = _v4splat(unsafe_load(cbI, 3))
            nicv = _v4splat(-unsafe_load(cbI, 3))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 4))
            cv = _v4splat(unsafe_load(cbI, 4))
            nicv = _v4splat(-unsafe_load(cbI, 4))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 5))
            cv = _v4splat(unsafe_load(cbI, 5))
            nicv = _v4splat(-unsafe_load(cbI, 5))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 6))
            cv = _v4splat(unsafe_load(cbI, 6))
            nicv = _v4splat(-unsafe_load(cbI, 6))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 7))
            cv = _v4splat(unsafe_load(cbI, 7))
            nicv = _v4splat(-unsafe_load(cbI, 7))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 8))
            cv = _v4splat(unsafe_load(cbI, 8))
            nicv = _v4splat(-unsafe_load(cbI, 8))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 9))
            cv = _v4splat(unsafe_load(cbI, 9))
            nicv = _v4splat(-unsafe_load(cbI, 9))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 10))
            cv = _v4splat(unsafe_load(cbI, 10))
            nicv = _v4splat(-unsafe_load(cbI, 10))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 11))
            cv = _v4splat(unsafe_load(cbI, 11))
            nicv = _v4splat(-unsafe_load(cbI, 11))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 12))
            cv = _v4splat(unsafe_load(cbI, 12))
            nicv = _v4splat(-unsafe_load(cbI, 12))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 13))
            cv = _v4splat(unsafe_load(cbI, 13))
            nicv = _v4splat(-unsafe_load(cbI, 13))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 14))
            cv = _v4splat(unsafe_load(cbI, 14))
            nicv = _v4splat(-unsafe_load(cbI, 14))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 15))
            cv = _v4splat(unsafe_load(cbI, 15))
            nicv = _v4splat(-unsafe_load(cbI, 15))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 16))
            cv = _v4splat(unsafe_load(cbI, 16))
            nicv = _v4splat(-unsafe_load(cbI, 16))
            xRA = _v4load(_padd(sr, 60))
            xIA = _v4load(_padd(sr, 124))
            xRB = _v4load(_padd(sr, 188))
            xIB = _v4load(_padd(sr, 252))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 1))
            pi = _v4splat(unsafe_load(invI, 1))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 0), nRA)
            _v4store!(_padd(sr, 64), nIA)
            _v4store!(_padd(sr, 128), nRB)
            _v4store!(_padd(sr, 192), nIB)
        else
            sRA = _v4load(_padd(sr, 0))
            sIA = _v4load(_padd(sr, 64))
            sRB = _v4load(_padd(sr, 128))
            sIB = _v4load(_padd(sr, 192))
            pr = _v4splat(unsafe_load(invR, 1))
            pi = _v4splat(unsafe_load(invI, 1))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 0), nRA)
            _v4store!(_padd(sr, 64), nIA)
            _v4store!(_padd(sr, 128), nRB)
            _v4store!(_padd(sr, 192), nIB)
            sRA = _v4load(_padd(sr, 4))
            sIA = _v4load(_padd(sr, 68))
            sRB = _v4load(_padd(sr, 132))
            sIB = _v4load(_padd(sr, 196))
            ncv = _v4splat(-unsafe_load(cbR, 17))
            cv = _v4splat(unsafe_load(cbI, 17))
            nicv = _v4splat(-unsafe_load(cbI, 17))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 2))
            pi = _v4splat(unsafe_load(invI, 2))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 4), nRA)
            _v4store!(_padd(sr, 68), nIA)
            _v4store!(_padd(sr, 132), nRB)
            _v4store!(_padd(sr, 196), nIB)
            sRA = _v4load(_padd(sr, 8))
            sIA = _v4load(_padd(sr, 72))
            sRB = _v4load(_padd(sr, 136))
            sIB = _v4load(_padd(sr, 200))
            ncv = _v4splat(-unsafe_load(cbR, 33))
            cv = _v4splat(unsafe_load(cbI, 33))
            nicv = _v4splat(-unsafe_load(cbI, 33))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 34))
            cv = _v4splat(unsafe_load(cbI, 34))
            nicv = _v4splat(-unsafe_load(cbI, 34))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 3))
            pi = _v4splat(unsafe_load(invI, 3))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 8), nRA)
            _v4store!(_padd(sr, 72), nIA)
            _v4store!(_padd(sr, 136), nRB)
            _v4store!(_padd(sr, 200), nIB)
            sRA = _v4load(_padd(sr, 12))
            sIA = _v4load(_padd(sr, 76))
            sRB = _v4load(_padd(sr, 140))
            sIB = _v4load(_padd(sr, 204))
            ncv = _v4splat(-unsafe_load(cbR, 49))
            cv = _v4splat(unsafe_load(cbI, 49))
            nicv = _v4splat(-unsafe_load(cbI, 49))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 50))
            cv = _v4splat(unsafe_load(cbI, 50))
            nicv = _v4splat(-unsafe_load(cbI, 50))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 51))
            cv = _v4splat(unsafe_load(cbI, 51))
            nicv = _v4splat(-unsafe_load(cbI, 51))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 4))
            pi = _v4splat(unsafe_load(invI, 4))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 12), nRA)
            _v4store!(_padd(sr, 76), nIA)
            _v4store!(_padd(sr, 140), nRB)
            _v4store!(_padd(sr, 204), nIB)
            sRA = _v4load(_padd(sr, 16))
            sIA = _v4load(_padd(sr, 80))
            sRB = _v4load(_padd(sr, 144))
            sIB = _v4load(_padd(sr, 208))
            ncv = _v4splat(-unsafe_load(cbR, 65))
            cv = _v4splat(unsafe_load(cbI, 65))
            nicv = _v4splat(-unsafe_load(cbI, 65))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 66))
            cv = _v4splat(unsafe_load(cbI, 66))
            nicv = _v4splat(-unsafe_load(cbI, 66))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 67))
            cv = _v4splat(unsafe_load(cbI, 67))
            nicv = _v4splat(-unsafe_load(cbI, 67))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 68))
            cv = _v4splat(unsafe_load(cbI, 68))
            nicv = _v4splat(-unsafe_load(cbI, 68))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 5))
            pi = _v4splat(unsafe_load(invI, 5))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 16), nRA)
            _v4store!(_padd(sr, 80), nIA)
            _v4store!(_padd(sr, 144), nRB)
            _v4store!(_padd(sr, 208), nIB)
            sRA = _v4load(_padd(sr, 20))
            sIA = _v4load(_padd(sr, 84))
            sRB = _v4load(_padd(sr, 148))
            sIB = _v4load(_padd(sr, 212))
            ncv = _v4splat(-unsafe_load(cbR, 81))
            cv = _v4splat(unsafe_load(cbI, 81))
            nicv = _v4splat(-unsafe_load(cbI, 81))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 82))
            cv = _v4splat(unsafe_load(cbI, 82))
            nicv = _v4splat(-unsafe_load(cbI, 82))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 83))
            cv = _v4splat(unsafe_load(cbI, 83))
            nicv = _v4splat(-unsafe_load(cbI, 83))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 84))
            cv = _v4splat(unsafe_load(cbI, 84))
            nicv = _v4splat(-unsafe_load(cbI, 84))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 85))
            cv = _v4splat(unsafe_load(cbI, 85))
            nicv = _v4splat(-unsafe_load(cbI, 85))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 6))
            pi = _v4splat(unsafe_load(invI, 6))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 20), nRA)
            _v4store!(_padd(sr, 84), nIA)
            _v4store!(_padd(sr, 148), nRB)
            _v4store!(_padd(sr, 212), nIB)
            sRA = _v4load(_padd(sr, 24))
            sIA = _v4load(_padd(sr, 88))
            sRB = _v4load(_padd(sr, 152))
            sIB = _v4load(_padd(sr, 216))
            ncv = _v4splat(-unsafe_load(cbR, 97))
            cv = _v4splat(unsafe_load(cbI, 97))
            nicv = _v4splat(-unsafe_load(cbI, 97))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 98))
            cv = _v4splat(unsafe_load(cbI, 98))
            nicv = _v4splat(-unsafe_load(cbI, 98))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 99))
            cv = _v4splat(unsafe_load(cbI, 99))
            nicv = _v4splat(-unsafe_load(cbI, 99))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 100))
            cv = _v4splat(unsafe_load(cbI, 100))
            nicv = _v4splat(-unsafe_load(cbI, 100))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 101))
            cv = _v4splat(unsafe_load(cbI, 101))
            nicv = _v4splat(-unsafe_load(cbI, 101))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 102))
            cv = _v4splat(unsafe_load(cbI, 102))
            nicv = _v4splat(-unsafe_load(cbI, 102))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 7))
            pi = _v4splat(unsafe_load(invI, 7))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 24), nRA)
            _v4store!(_padd(sr, 88), nIA)
            _v4store!(_padd(sr, 152), nRB)
            _v4store!(_padd(sr, 216), nIB)
            sRA = _v4load(_padd(sr, 28))
            sIA = _v4load(_padd(sr, 92))
            sRB = _v4load(_padd(sr, 156))
            sIB = _v4load(_padd(sr, 220))
            ncv = _v4splat(-unsafe_load(cbR, 113))
            cv = _v4splat(unsafe_load(cbI, 113))
            nicv = _v4splat(-unsafe_load(cbI, 113))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 114))
            cv = _v4splat(unsafe_load(cbI, 114))
            nicv = _v4splat(-unsafe_load(cbI, 114))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 115))
            cv = _v4splat(unsafe_load(cbI, 115))
            nicv = _v4splat(-unsafe_load(cbI, 115))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 116))
            cv = _v4splat(unsafe_load(cbI, 116))
            nicv = _v4splat(-unsafe_load(cbI, 116))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 117))
            cv = _v4splat(unsafe_load(cbI, 117))
            nicv = _v4splat(-unsafe_load(cbI, 117))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 118))
            cv = _v4splat(unsafe_load(cbI, 118))
            nicv = _v4splat(-unsafe_load(cbI, 118))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 119))
            cv = _v4splat(unsafe_load(cbI, 119))
            nicv = _v4splat(-unsafe_load(cbI, 119))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 8))
            pi = _v4splat(unsafe_load(invI, 8))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 28), nRA)
            _v4store!(_padd(sr, 92), nIA)
            _v4store!(_padd(sr, 156), nRB)
            _v4store!(_padd(sr, 220), nIB)
            sRA = _v4load(_padd(sr, 32))
            sIA = _v4load(_padd(sr, 96))
            sRB = _v4load(_padd(sr, 160))
            sIB = _v4load(_padd(sr, 224))
            ncv = _v4splat(-unsafe_load(cbR, 129))
            cv = _v4splat(unsafe_load(cbI, 129))
            nicv = _v4splat(-unsafe_load(cbI, 129))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 130))
            cv = _v4splat(unsafe_load(cbI, 130))
            nicv = _v4splat(-unsafe_load(cbI, 130))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 131))
            cv = _v4splat(unsafe_load(cbI, 131))
            nicv = _v4splat(-unsafe_load(cbI, 131))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 132))
            cv = _v4splat(unsafe_load(cbI, 132))
            nicv = _v4splat(-unsafe_load(cbI, 132))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 133))
            cv = _v4splat(unsafe_load(cbI, 133))
            nicv = _v4splat(-unsafe_load(cbI, 133))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 134))
            cv = _v4splat(unsafe_load(cbI, 134))
            nicv = _v4splat(-unsafe_load(cbI, 134))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 135))
            cv = _v4splat(unsafe_load(cbI, 135))
            nicv = _v4splat(-unsafe_load(cbI, 135))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 136))
            cv = _v4splat(unsafe_load(cbI, 136))
            nicv = _v4splat(-unsafe_load(cbI, 136))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 9))
            pi = _v4splat(unsafe_load(invI, 9))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 32), nRA)
            _v4store!(_padd(sr, 96), nIA)
            _v4store!(_padd(sr, 160), nRB)
            _v4store!(_padd(sr, 224), nIB)
            sRA = _v4load(_padd(sr, 36))
            sIA = _v4load(_padd(sr, 100))
            sRB = _v4load(_padd(sr, 164))
            sIB = _v4load(_padd(sr, 228))
            ncv = _v4splat(-unsafe_load(cbR, 145))
            cv = _v4splat(unsafe_load(cbI, 145))
            nicv = _v4splat(-unsafe_load(cbI, 145))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 146))
            cv = _v4splat(unsafe_load(cbI, 146))
            nicv = _v4splat(-unsafe_load(cbI, 146))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 147))
            cv = _v4splat(unsafe_load(cbI, 147))
            nicv = _v4splat(-unsafe_load(cbI, 147))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 148))
            cv = _v4splat(unsafe_load(cbI, 148))
            nicv = _v4splat(-unsafe_load(cbI, 148))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 149))
            cv = _v4splat(unsafe_load(cbI, 149))
            nicv = _v4splat(-unsafe_load(cbI, 149))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 150))
            cv = _v4splat(unsafe_load(cbI, 150))
            nicv = _v4splat(-unsafe_load(cbI, 150))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 151))
            cv = _v4splat(unsafe_load(cbI, 151))
            nicv = _v4splat(-unsafe_load(cbI, 151))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 152))
            cv = _v4splat(unsafe_load(cbI, 152))
            nicv = _v4splat(-unsafe_load(cbI, 152))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 153))
            cv = _v4splat(unsafe_load(cbI, 153))
            nicv = _v4splat(-unsafe_load(cbI, 153))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 10))
            pi = _v4splat(unsafe_load(invI, 10))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 36), nRA)
            _v4store!(_padd(sr, 100), nIA)
            _v4store!(_padd(sr, 164), nRB)
            _v4store!(_padd(sr, 228), nIB)
            sRA = _v4load(_padd(sr, 40))
            sIA = _v4load(_padd(sr, 104))
            sRB = _v4load(_padd(sr, 168))
            sIB = _v4load(_padd(sr, 232))
            ncv = _v4splat(-unsafe_load(cbR, 161))
            cv = _v4splat(unsafe_load(cbI, 161))
            nicv = _v4splat(-unsafe_load(cbI, 161))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 162))
            cv = _v4splat(unsafe_load(cbI, 162))
            nicv = _v4splat(-unsafe_load(cbI, 162))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 163))
            cv = _v4splat(unsafe_load(cbI, 163))
            nicv = _v4splat(-unsafe_load(cbI, 163))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 164))
            cv = _v4splat(unsafe_load(cbI, 164))
            nicv = _v4splat(-unsafe_load(cbI, 164))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 165))
            cv = _v4splat(unsafe_load(cbI, 165))
            nicv = _v4splat(-unsafe_load(cbI, 165))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 166))
            cv = _v4splat(unsafe_load(cbI, 166))
            nicv = _v4splat(-unsafe_load(cbI, 166))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 167))
            cv = _v4splat(unsafe_load(cbI, 167))
            nicv = _v4splat(-unsafe_load(cbI, 167))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 168))
            cv = _v4splat(unsafe_load(cbI, 168))
            nicv = _v4splat(-unsafe_load(cbI, 168))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 169))
            cv = _v4splat(unsafe_load(cbI, 169))
            nicv = _v4splat(-unsafe_load(cbI, 169))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 170))
            cv = _v4splat(unsafe_load(cbI, 170))
            nicv = _v4splat(-unsafe_load(cbI, 170))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 11))
            pi = _v4splat(unsafe_load(invI, 11))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 40), nRA)
            _v4store!(_padd(sr, 104), nIA)
            _v4store!(_padd(sr, 168), nRB)
            _v4store!(_padd(sr, 232), nIB)
            sRA = _v4load(_padd(sr, 44))
            sIA = _v4load(_padd(sr, 108))
            sRB = _v4load(_padd(sr, 172))
            sIB = _v4load(_padd(sr, 236))
            ncv = _v4splat(-unsafe_load(cbR, 177))
            cv = _v4splat(unsafe_load(cbI, 177))
            nicv = _v4splat(-unsafe_load(cbI, 177))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 178))
            cv = _v4splat(unsafe_load(cbI, 178))
            nicv = _v4splat(-unsafe_load(cbI, 178))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 179))
            cv = _v4splat(unsafe_load(cbI, 179))
            nicv = _v4splat(-unsafe_load(cbI, 179))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 180))
            cv = _v4splat(unsafe_load(cbI, 180))
            nicv = _v4splat(-unsafe_load(cbI, 180))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 181))
            cv = _v4splat(unsafe_load(cbI, 181))
            nicv = _v4splat(-unsafe_load(cbI, 181))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 182))
            cv = _v4splat(unsafe_load(cbI, 182))
            nicv = _v4splat(-unsafe_load(cbI, 182))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 183))
            cv = _v4splat(unsafe_load(cbI, 183))
            nicv = _v4splat(-unsafe_load(cbI, 183))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 184))
            cv = _v4splat(unsafe_load(cbI, 184))
            nicv = _v4splat(-unsafe_load(cbI, 184))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 185))
            cv = _v4splat(unsafe_load(cbI, 185))
            nicv = _v4splat(-unsafe_load(cbI, 185))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 186))
            cv = _v4splat(unsafe_load(cbI, 186))
            nicv = _v4splat(-unsafe_load(cbI, 186))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 187))
            cv = _v4splat(unsafe_load(cbI, 187))
            nicv = _v4splat(-unsafe_load(cbI, 187))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 12))
            pi = _v4splat(unsafe_load(invI, 12))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 44), nRA)
            _v4store!(_padd(sr, 108), nIA)
            _v4store!(_padd(sr, 172), nRB)
            _v4store!(_padd(sr, 236), nIB)
            sRA = _v4load(_padd(sr, 48))
            sIA = _v4load(_padd(sr, 112))
            sRB = _v4load(_padd(sr, 176))
            sIB = _v4load(_padd(sr, 240))
            ncv = _v4splat(-unsafe_load(cbR, 193))
            cv = _v4splat(unsafe_load(cbI, 193))
            nicv = _v4splat(-unsafe_load(cbI, 193))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 194))
            cv = _v4splat(unsafe_load(cbI, 194))
            nicv = _v4splat(-unsafe_load(cbI, 194))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 195))
            cv = _v4splat(unsafe_load(cbI, 195))
            nicv = _v4splat(-unsafe_load(cbI, 195))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 196))
            cv = _v4splat(unsafe_load(cbI, 196))
            nicv = _v4splat(-unsafe_load(cbI, 196))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 197))
            cv = _v4splat(unsafe_load(cbI, 197))
            nicv = _v4splat(-unsafe_load(cbI, 197))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 198))
            cv = _v4splat(unsafe_load(cbI, 198))
            nicv = _v4splat(-unsafe_load(cbI, 198))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 199))
            cv = _v4splat(unsafe_load(cbI, 199))
            nicv = _v4splat(-unsafe_load(cbI, 199))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 200))
            cv = _v4splat(unsafe_load(cbI, 200))
            nicv = _v4splat(-unsafe_load(cbI, 200))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 201))
            cv = _v4splat(unsafe_load(cbI, 201))
            nicv = _v4splat(-unsafe_load(cbI, 201))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 202))
            cv = _v4splat(unsafe_load(cbI, 202))
            nicv = _v4splat(-unsafe_load(cbI, 202))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 203))
            cv = _v4splat(unsafe_load(cbI, 203))
            nicv = _v4splat(-unsafe_load(cbI, 203))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 204))
            cv = _v4splat(unsafe_load(cbI, 204))
            nicv = _v4splat(-unsafe_load(cbI, 204))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 13))
            pi = _v4splat(unsafe_load(invI, 13))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 48), nRA)
            _v4store!(_padd(sr, 112), nIA)
            _v4store!(_padd(sr, 176), nRB)
            _v4store!(_padd(sr, 240), nIB)
            sRA = _v4load(_padd(sr, 52))
            sIA = _v4load(_padd(sr, 116))
            sRB = _v4load(_padd(sr, 180))
            sIB = _v4load(_padd(sr, 244))
            ncv = _v4splat(-unsafe_load(cbR, 209))
            cv = _v4splat(unsafe_load(cbI, 209))
            nicv = _v4splat(-unsafe_load(cbI, 209))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 210))
            cv = _v4splat(unsafe_load(cbI, 210))
            nicv = _v4splat(-unsafe_load(cbI, 210))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 211))
            cv = _v4splat(unsafe_load(cbI, 211))
            nicv = _v4splat(-unsafe_load(cbI, 211))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 212))
            cv = _v4splat(unsafe_load(cbI, 212))
            nicv = _v4splat(-unsafe_load(cbI, 212))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 213))
            cv = _v4splat(unsafe_load(cbI, 213))
            nicv = _v4splat(-unsafe_load(cbI, 213))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 214))
            cv = _v4splat(unsafe_load(cbI, 214))
            nicv = _v4splat(-unsafe_load(cbI, 214))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 215))
            cv = _v4splat(unsafe_load(cbI, 215))
            nicv = _v4splat(-unsafe_load(cbI, 215))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 216))
            cv = _v4splat(unsafe_load(cbI, 216))
            nicv = _v4splat(-unsafe_load(cbI, 216))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 217))
            cv = _v4splat(unsafe_load(cbI, 217))
            nicv = _v4splat(-unsafe_load(cbI, 217))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 218))
            cv = _v4splat(unsafe_load(cbI, 218))
            nicv = _v4splat(-unsafe_load(cbI, 218))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 219))
            cv = _v4splat(unsafe_load(cbI, 219))
            nicv = _v4splat(-unsafe_load(cbI, 219))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 220))
            cv = _v4splat(unsafe_load(cbI, 220))
            nicv = _v4splat(-unsafe_load(cbI, 220))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 221))
            cv = _v4splat(unsafe_load(cbI, 221))
            nicv = _v4splat(-unsafe_load(cbI, 221))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 14))
            pi = _v4splat(unsafe_load(invI, 14))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 52), nRA)
            _v4store!(_padd(sr, 116), nIA)
            _v4store!(_padd(sr, 180), nRB)
            _v4store!(_padd(sr, 244), nIB)
            sRA = _v4load(_padd(sr, 56))
            sIA = _v4load(_padd(sr, 120))
            sRB = _v4load(_padd(sr, 184))
            sIB = _v4load(_padd(sr, 248))
            ncv = _v4splat(-unsafe_load(cbR, 225))
            cv = _v4splat(unsafe_load(cbI, 225))
            nicv = _v4splat(-unsafe_load(cbI, 225))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 226))
            cv = _v4splat(unsafe_load(cbI, 226))
            nicv = _v4splat(-unsafe_load(cbI, 226))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 227))
            cv = _v4splat(unsafe_load(cbI, 227))
            nicv = _v4splat(-unsafe_load(cbI, 227))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 228))
            cv = _v4splat(unsafe_load(cbI, 228))
            nicv = _v4splat(-unsafe_load(cbI, 228))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 229))
            cv = _v4splat(unsafe_load(cbI, 229))
            nicv = _v4splat(-unsafe_load(cbI, 229))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 230))
            cv = _v4splat(unsafe_load(cbI, 230))
            nicv = _v4splat(-unsafe_load(cbI, 230))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 231))
            cv = _v4splat(unsafe_load(cbI, 231))
            nicv = _v4splat(-unsafe_load(cbI, 231))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 232))
            cv = _v4splat(unsafe_load(cbI, 232))
            nicv = _v4splat(-unsafe_load(cbI, 232))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 233))
            cv = _v4splat(unsafe_load(cbI, 233))
            nicv = _v4splat(-unsafe_load(cbI, 233))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 234))
            cv = _v4splat(unsafe_load(cbI, 234))
            nicv = _v4splat(-unsafe_load(cbI, 234))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 235))
            cv = _v4splat(unsafe_load(cbI, 235))
            nicv = _v4splat(-unsafe_load(cbI, 235))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 236))
            cv = _v4splat(unsafe_load(cbI, 236))
            nicv = _v4splat(-unsafe_load(cbI, 236))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 237))
            cv = _v4splat(unsafe_load(cbI, 237))
            nicv = _v4splat(-unsafe_load(cbI, 237))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 238))
            cv = _v4splat(unsafe_load(cbI, 238))
            nicv = _v4splat(-unsafe_load(cbI, 238))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 15))
            pi = _v4splat(unsafe_load(invI, 15))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 56), nRA)
            _v4store!(_padd(sr, 120), nIA)
            _v4store!(_padd(sr, 184), nRB)
            _v4store!(_padd(sr, 248), nIB)
            sRA = _v4load(_padd(sr, 60))
            sIA = _v4load(_padd(sr, 124))
            sRB = _v4load(_padd(sr, 188))
            sIB = _v4load(_padd(sr, 252))
            ncv = _v4splat(-unsafe_load(cbR, 241))
            cv = _v4splat(unsafe_load(cbI, 241))
            nicv = _v4splat(-unsafe_load(cbI, 241))
            xRA = _v4load(_padd(sr, 0))
            xIA = _v4load(_padd(sr, 64))
            xRB = _v4load(_padd(sr, 128))
            xIB = _v4load(_padd(sr, 192))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 242))
            cv = _v4splat(unsafe_load(cbI, 242))
            nicv = _v4splat(-unsafe_load(cbI, 242))
            xRA = _v4load(_padd(sr, 4))
            xIA = _v4load(_padd(sr, 68))
            xRB = _v4load(_padd(sr, 132))
            xIB = _v4load(_padd(sr, 196))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 243))
            cv = _v4splat(unsafe_load(cbI, 243))
            nicv = _v4splat(-unsafe_load(cbI, 243))
            xRA = _v4load(_padd(sr, 8))
            xIA = _v4load(_padd(sr, 72))
            xRB = _v4load(_padd(sr, 136))
            xIB = _v4load(_padd(sr, 200))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 244))
            cv = _v4splat(unsafe_load(cbI, 244))
            nicv = _v4splat(-unsafe_load(cbI, 244))
            xRA = _v4load(_padd(sr, 12))
            xIA = _v4load(_padd(sr, 76))
            xRB = _v4load(_padd(sr, 140))
            xIB = _v4load(_padd(sr, 204))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 245))
            cv = _v4splat(unsafe_load(cbI, 245))
            nicv = _v4splat(-unsafe_load(cbI, 245))
            xRA = _v4load(_padd(sr, 16))
            xIA = _v4load(_padd(sr, 80))
            xRB = _v4load(_padd(sr, 144))
            xIB = _v4load(_padd(sr, 208))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 246))
            cv = _v4splat(unsafe_load(cbI, 246))
            nicv = _v4splat(-unsafe_load(cbI, 246))
            xRA = _v4load(_padd(sr, 20))
            xIA = _v4load(_padd(sr, 84))
            xRB = _v4load(_padd(sr, 148))
            xIB = _v4load(_padd(sr, 212))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 247))
            cv = _v4splat(unsafe_load(cbI, 247))
            nicv = _v4splat(-unsafe_load(cbI, 247))
            xRA = _v4load(_padd(sr, 24))
            xIA = _v4load(_padd(sr, 88))
            xRB = _v4load(_padd(sr, 152))
            xIB = _v4load(_padd(sr, 216))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 248))
            cv = _v4splat(unsafe_load(cbI, 248))
            nicv = _v4splat(-unsafe_load(cbI, 248))
            xRA = _v4load(_padd(sr, 28))
            xIA = _v4load(_padd(sr, 92))
            xRB = _v4load(_padd(sr, 156))
            xIB = _v4load(_padd(sr, 220))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 249))
            cv = _v4splat(unsafe_load(cbI, 249))
            nicv = _v4splat(-unsafe_load(cbI, 249))
            xRA = _v4load(_padd(sr, 32))
            xIA = _v4load(_padd(sr, 96))
            xRB = _v4load(_padd(sr, 160))
            xIB = _v4load(_padd(sr, 224))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 250))
            cv = _v4splat(unsafe_load(cbI, 250))
            nicv = _v4splat(-unsafe_load(cbI, 250))
            xRA = _v4load(_padd(sr, 36))
            xIA = _v4load(_padd(sr, 100))
            xRB = _v4load(_padd(sr, 164))
            xIB = _v4load(_padd(sr, 228))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 251))
            cv = _v4splat(unsafe_load(cbI, 251))
            nicv = _v4splat(-unsafe_load(cbI, 251))
            xRA = _v4load(_padd(sr, 40))
            xIA = _v4load(_padd(sr, 104))
            xRB = _v4load(_padd(sr, 168))
            xIB = _v4load(_padd(sr, 232))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 252))
            cv = _v4splat(unsafe_load(cbI, 252))
            nicv = _v4splat(-unsafe_load(cbI, 252))
            xRA = _v4load(_padd(sr, 44))
            xIA = _v4load(_padd(sr, 108))
            xRB = _v4load(_padd(sr, 172))
            xIB = _v4load(_padd(sr, 236))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 253))
            cv = _v4splat(unsafe_load(cbI, 253))
            nicv = _v4splat(-unsafe_load(cbI, 253))
            xRA = _v4load(_padd(sr, 48))
            xIA = _v4load(_padd(sr, 112))
            xRB = _v4load(_padd(sr, 176))
            xIB = _v4load(_padd(sr, 240))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 254))
            cv = _v4splat(unsafe_load(cbI, 254))
            nicv = _v4splat(-unsafe_load(cbI, 254))
            xRA = _v4load(_padd(sr, 52))
            xIA = _v4load(_padd(sr, 116))
            xRB = _v4load(_padd(sr, 180))
            xIB = _v4load(_padd(sr, 244))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            ncv = _v4splat(-unsafe_load(cbR, 255))
            cv = _v4splat(unsafe_load(cbI, 255))
            nicv = _v4splat(-unsafe_load(cbI, 255))
            xRA = _v4load(_padd(sr, 56))
            xIA = _v4load(_padd(sr, 120))
            xRB = _v4load(_padd(sr, 184))
            xIB = _v4load(_padd(sr, 248))
            sRA = _v4fmadd(ncv, xRA, sRA)
            sRB = _v4fmadd(ncv, xRB, sRB)
            sIA = _v4fmadd(ncv, xIA, sIA)
            sIB = _v4fmadd(ncv, xIB, sIB)
            sRA = _v4fmadd(cv, xIA, sRA)
            sRB = _v4fmadd(cv, xIB, sRB)
            sIA = _v4fmadd(nicv, xRA, sIA)
            sIB = _v4fmadd(nicv, xRB, sIB)
            pr = _v4splat(unsafe_load(invR, 16))
            pi = _v4splat(unsafe_load(invI, 16))
            nRA = _v4add(_v4mul(pr, sRA), _v4mul(pi, sIA))
            nIA = _v4sub(_v4mul(pr, sIA), _v4mul(pi, sRA))
            nRB = _v4add(_v4mul(pr, sRB), _v4mul(pi, sIB))
            nIB = _v4sub(_v4mul(pr, sIB), _v4mul(pi, sRB))
            _v4store!(_padd(sr, 60), nRA)
            _v4store!(_padd(sr, 124), nIA)
            _v4store!(_padd(sr, 188), nRB)
            _v4store!(_padd(sr, 252), nIB)
        end
        rowout = _padd(X, (r + 0) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 0 + c * 4 + 0 + 1)
            im = unsafe_load(sr, 64 + c * 4 + 0 + 1)
            unsafe_store!(rowout, ComplexF64(re, im), c + 1)
        end
        rowout = _padd(X, (r + 1) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 0 + c * 4 + 1 + 1)
            im = unsafe_load(sr, 64 + c * 4 + 1 + 1)
            unsafe_store!(rowout, ComplexF64(re, im), c + 1)
        end
        rowout = _padd(X, (r + 2) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 0 + c * 4 + 2 + 1)
            im = unsafe_load(sr, 64 + c * 4 + 2 + 1)
            unsafe_store!(rowout, ComplexF64(re, im), c + 1)
        end
        rowout = _padd(X, (r + 3) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 0 + c * 4 + 3 + 1)
            im = unsafe_load(sr, 64 + c * 4 + 3 + 1)
            unsafe_store!(rowout, ComplexF64(re, im), c + 1)
        end
        rowout = _padd(X, (r + 4) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 128 + c * 4 + 0 + 1)
            im = unsafe_load(sr, 192 + c * 4 + 0 + 1)
            unsafe_store!(rowout, ComplexF64(re, im), c + 1)
        end
        rowout = _padd(X, (r + 5) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 128 + c * 4 + 1 + 1)
            im = unsafe_load(sr, 192 + c * 4 + 1 + 1)
            unsafe_store!(rowout, ComplexF64(re, im), c + 1)
        end
        rowout = _padd(X, (r + 6) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 128 + c * 4 + 2 + 1)
            im = unsafe_load(sr, 192 + c * 4 + 2 + 1)
            unsafe_store!(rowout, ComplexF64(re, im), c + 1)
        end
        rowout = _padd(X, (r + 7) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 128 + c * 4 + 3 + 1)
            im = unsafe_load(sr, 192 + c * 4 + 3 + 1)
            unsafe_store!(rowout, ComplexF64(re, im), c + 1)
        end
        r += 8
    end
    while r < m
        xrow = _padd(X, r * ldx + c0)
        if !upper
            cc = 15
            while cc >= 0
                s = unsafe_load(xrow, cc + 1)
                q = cc + 1
                while q < 16
                    cr = unsafe_load(cbR, cc * 16 + q + 1)
                    ci = unsafe_load(cbI, cc * 16 + q + 1)
                    s -= ComplexF64(cr, ci) * unsafe_load(xrow, q + 1)
                    q += 1
                end
                pr = unsafe_load(invR, cc + 1)
                pi = unsafe_load(invI, cc + 1)
                s = ComplexF64(pr * real(s) + pi * imag(s), pr * imag(s) - pi * real(s))
                unsafe_store!(xrow, s, cc + 1)
                cc -= 1
            end
        else
            for cc in 0:15
                s = unsafe_load(xrow, cc + 1)
                for q in 0:(cc - 1)
                    cr = unsafe_load(cbR, cc * 16 + q + 1)
                    ci = unsafe_load(cbI, cc * 16 + q + 1)
                    s -= ComplexF64(cr, ci) * unsafe_load(xrow, q + 1)
                end
                pr = unsafe_load(invR, cc + 1)
                pi = unsafe_load(invI, cc + 1)
                s = ComplexF64(pr * real(s) + pi * imag(s), pr * imag(s) - pi * real(s))
                unsafe_store!(xrow, s, cc + 1)
            end
        end
        r += 1
    end
    return nothing
end

function _trsm_right_fixed16_cplx_f32!(
    ::Type{ComplexF32},
    A::Ptr{ComplexF32},
    lda::Int,
    X::Ptr{ComplexF32},
    ldx::Int,
    m::Int,
    c0::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{ComplexF32},
)
    R = _real_type(ComplexF32)
    sr = _as_realptr(R, scratch)
    cbR = _padd(sr, 512)
    cbI = _padd(sr, 768)
    invR = _padd(sr, 1024)
    invI = _padd(sr, 1040)
    for cc in 0:15
        if !upper
            for q in (cc + 1):15
                v = _tri_elem_ptr(ComplexF32, A, lda, c0 + q, c0 + cc, tr, cj, false)
                unsafe_store!(cbR, real(v), cc * 16 + q + 1)
                unsafe_store!(cbI, imag(v), cc * 16 + q + 1)
            end
        else
            for q in 0:(cc - 1)
                v = _tri_elem_ptr(ComplexF32, A, lda, c0 + q, c0 + cc, tr, cj, false)
                unsafe_store!(cbR, real(v), cc * 16 + q + 1)
                unsafe_store!(cbI, imag(v), cc * 16 + q + 1)
            end
        end
        if unit
            unsafe_store!(invR, one(R), cc + 1)
            unsafe_store!(invI, zero(R), cc + 1)
        else
            d = _tri_elem_ptr(ComplexF32, A, lda, c0 + cc, c0 + cc, tr, cj, false)
            pr, pi = _crecip_parts(real(d), imag(d))
            unsafe_store!(invR, pr, cc + 1)
            unsafe_store!(invI, pi, cc + 1)
        end
    end
    r = 0
    while r + 16 <= m
        rowptr = _padd(X, (r + 0) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 0 + c * 8 + 0 + 1)
            unsafe_store!(sr, imag(v), 128 + c * 8 + 0 + 1)
        end
        rowptr = _padd(X, (r + 1) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 0 + c * 8 + 1 + 1)
            unsafe_store!(sr, imag(v), 128 + c * 8 + 1 + 1)
        end
        rowptr = _padd(X, (r + 2) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 0 + c * 8 + 2 + 1)
            unsafe_store!(sr, imag(v), 128 + c * 8 + 2 + 1)
        end
        rowptr = _padd(X, (r + 3) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 0 + c * 8 + 3 + 1)
            unsafe_store!(sr, imag(v), 128 + c * 8 + 3 + 1)
        end
        rowptr = _padd(X, (r + 4) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 0 + c * 8 + 4 + 1)
            unsafe_store!(sr, imag(v), 128 + c * 8 + 4 + 1)
        end
        rowptr = _padd(X, (r + 5) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 0 + c * 8 + 5 + 1)
            unsafe_store!(sr, imag(v), 128 + c * 8 + 5 + 1)
        end
        rowptr = _padd(X, (r + 6) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 0 + c * 8 + 6 + 1)
            unsafe_store!(sr, imag(v), 128 + c * 8 + 6 + 1)
        end
        rowptr = _padd(X, (r + 7) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 0 + c * 8 + 7 + 1)
            unsafe_store!(sr, imag(v), 128 + c * 8 + 7 + 1)
        end
        rowptr = _padd(X, (r + 8) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 256 + c * 8 + 0 + 1)
            unsafe_store!(sr, imag(v), 384 + c * 8 + 0 + 1)
        end
        rowptr = _padd(X, (r + 9) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 256 + c * 8 + 1 + 1)
            unsafe_store!(sr, imag(v), 384 + c * 8 + 1 + 1)
        end
        rowptr = _padd(X, (r + 10) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 256 + c * 8 + 2 + 1)
            unsafe_store!(sr, imag(v), 384 + c * 8 + 2 + 1)
        end
        rowptr = _padd(X, (r + 11) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 256 + c * 8 + 3 + 1)
            unsafe_store!(sr, imag(v), 384 + c * 8 + 3 + 1)
        end
        rowptr = _padd(X, (r + 12) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 256 + c * 8 + 4 + 1)
            unsafe_store!(sr, imag(v), 384 + c * 8 + 4 + 1)
        end
        rowptr = _padd(X, (r + 13) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 256 + c * 8 + 5 + 1)
            unsafe_store!(sr, imag(v), 384 + c * 8 + 5 + 1)
        end
        rowptr = _padd(X, (r + 14) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 256 + c * 8 + 6 + 1)
            unsafe_store!(sr, imag(v), 384 + c * 8 + 6 + 1)
        end
        rowptr = _padd(X, (r + 15) * ldx + c0)
        for c in 0:15
            v = unsafe_load(rowptr, c + 1)
            unsafe_store!(sr, real(v), 256 + c * 8 + 7 + 1)
            unsafe_store!(sr, imag(v), 384 + c * 8 + 7 + 1)
        end
        if !upper
            sRA = _v8load(_padd(sr, 120))
            sIA = _v8load(_padd(sr, 248))
            sRB = _v8load(_padd(sr, 376))
            sIB = _v8load(_padd(sr, 504))
            pr = _v8splat(unsafe_load(invR, 16))
            pi = _v8splat(unsafe_load(invI, 16))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 120), nRA)
            _v8store!(_padd(sr, 248), nIA)
            _v8store!(_padd(sr, 376), nRB)
            _v8store!(_padd(sr, 504), nIB)
            sRA = _v8load(_padd(sr, 112))
            sIA = _v8load(_padd(sr, 240))
            sRB = _v8load(_padd(sr, 368))
            sIB = _v8load(_padd(sr, 496))
            ncv = _v8splat(-unsafe_load(cbR, 240))
            cv = _v8splat(unsafe_load(cbI, 240))
            nicv = _v8splat(-unsafe_load(cbI, 240))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 15))
            pi = _v8splat(unsafe_load(invI, 15))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 112), nRA)
            _v8store!(_padd(sr, 240), nIA)
            _v8store!(_padd(sr, 368), nRB)
            _v8store!(_padd(sr, 496), nIB)
            sRA = _v8load(_padd(sr, 104))
            sIA = _v8load(_padd(sr, 232))
            sRB = _v8load(_padd(sr, 360))
            sIB = _v8load(_padd(sr, 488))
            ncv = _v8splat(-unsafe_load(cbR, 223))
            cv = _v8splat(unsafe_load(cbI, 223))
            nicv = _v8splat(-unsafe_load(cbI, 223))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 224))
            cv = _v8splat(unsafe_load(cbI, 224))
            nicv = _v8splat(-unsafe_load(cbI, 224))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 14))
            pi = _v8splat(unsafe_load(invI, 14))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 104), nRA)
            _v8store!(_padd(sr, 232), nIA)
            _v8store!(_padd(sr, 360), nRB)
            _v8store!(_padd(sr, 488), nIB)
            sRA = _v8load(_padd(sr, 96))
            sIA = _v8load(_padd(sr, 224))
            sRB = _v8load(_padd(sr, 352))
            sIB = _v8load(_padd(sr, 480))
            ncv = _v8splat(-unsafe_load(cbR, 206))
            cv = _v8splat(unsafe_load(cbI, 206))
            nicv = _v8splat(-unsafe_load(cbI, 206))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 207))
            cv = _v8splat(unsafe_load(cbI, 207))
            nicv = _v8splat(-unsafe_load(cbI, 207))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 208))
            cv = _v8splat(unsafe_load(cbI, 208))
            nicv = _v8splat(-unsafe_load(cbI, 208))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 13))
            pi = _v8splat(unsafe_load(invI, 13))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 96), nRA)
            _v8store!(_padd(sr, 224), nIA)
            _v8store!(_padd(sr, 352), nRB)
            _v8store!(_padd(sr, 480), nIB)
            sRA = _v8load(_padd(sr, 88))
            sIA = _v8load(_padd(sr, 216))
            sRB = _v8load(_padd(sr, 344))
            sIB = _v8load(_padd(sr, 472))
            ncv = _v8splat(-unsafe_load(cbR, 189))
            cv = _v8splat(unsafe_load(cbI, 189))
            nicv = _v8splat(-unsafe_load(cbI, 189))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 190))
            cv = _v8splat(unsafe_load(cbI, 190))
            nicv = _v8splat(-unsafe_load(cbI, 190))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 191))
            cv = _v8splat(unsafe_load(cbI, 191))
            nicv = _v8splat(-unsafe_load(cbI, 191))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 192))
            cv = _v8splat(unsafe_load(cbI, 192))
            nicv = _v8splat(-unsafe_load(cbI, 192))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 12))
            pi = _v8splat(unsafe_load(invI, 12))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 88), nRA)
            _v8store!(_padd(sr, 216), nIA)
            _v8store!(_padd(sr, 344), nRB)
            _v8store!(_padd(sr, 472), nIB)
            sRA = _v8load(_padd(sr, 80))
            sIA = _v8load(_padd(sr, 208))
            sRB = _v8load(_padd(sr, 336))
            sIB = _v8load(_padd(sr, 464))
            ncv = _v8splat(-unsafe_load(cbR, 172))
            cv = _v8splat(unsafe_load(cbI, 172))
            nicv = _v8splat(-unsafe_load(cbI, 172))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 173))
            cv = _v8splat(unsafe_load(cbI, 173))
            nicv = _v8splat(-unsafe_load(cbI, 173))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 174))
            cv = _v8splat(unsafe_load(cbI, 174))
            nicv = _v8splat(-unsafe_load(cbI, 174))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 175))
            cv = _v8splat(unsafe_load(cbI, 175))
            nicv = _v8splat(-unsafe_load(cbI, 175))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 176))
            cv = _v8splat(unsafe_load(cbI, 176))
            nicv = _v8splat(-unsafe_load(cbI, 176))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 11))
            pi = _v8splat(unsafe_load(invI, 11))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 80), nRA)
            _v8store!(_padd(sr, 208), nIA)
            _v8store!(_padd(sr, 336), nRB)
            _v8store!(_padd(sr, 464), nIB)
            sRA = _v8load(_padd(sr, 72))
            sIA = _v8load(_padd(sr, 200))
            sRB = _v8load(_padd(sr, 328))
            sIB = _v8load(_padd(sr, 456))
            ncv = _v8splat(-unsafe_load(cbR, 155))
            cv = _v8splat(unsafe_load(cbI, 155))
            nicv = _v8splat(-unsafe_load(cbI, 155))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 156))
            cv = _v8splat(unsafe_load(cbI, 156))
            nicv = _v8splat(-unsafe_load(cbI, 156))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 157))
            cv = _v8splat(unsafe_load(cbI, 157))
            nicv = _v8splat(-unsafe_load(cbI, 157))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 158))
            cv = _v8splat(unsafe_load(cbI, 158))
            nicv = _v8splat(-unsafe_load(cbI, 158))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 159))
            cv = _v8splat(unsafe_load(cbI, 159))
            nicv = _v8splat(-unsafe_load(cbI, 159))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 160))
            cv = _v8splat(unsafe_load(cbI, 160))
            nicv = _v8splat(-unsafe_load(cbI, 160))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 10))
            pi = _v8splat(unsafe_load(invI, 10))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 72), nRA)
            _v8store!(_padd(sr, 200), nIA)
            _v8store!(_padd(sr, 328), nRB)
            _v8store!(_padd(sr, 456), nIB)
            sRA = _v8load(_padd(sr, 64))
            sIA = _v8load(_padd(sr, 192))
            sRB = _v8load(_padd(sr, 320))
            sIB = _v8load(_padd(sr, 448))
            ncv = _v8splat(-unsafe_load(cbR, 138))
            cv = _v8splat(unsafe_load(cbI, 138))
            nicv = _v8splat(-unsafe_load(cbI, 138))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 139))
            cv = _v8splat(unsafe_load(cbI, 139))
            nicv = _v8splat(-unsafe_load(cbI, 139))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 140))
            cv = _v8splat(unsafe_load(cbI, 140))
            nicv = _v8splat(-unsafe_load(cbI, 140))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 141))
            cv = _v8splat(unsafe_load(cbI, 141))
            nicv = _v8splat(-unsafe_load(cbI, 141))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 142))
            cv = _v8splat(unsafe_load(cbI, 142))
            nicv = _v8splat(-unsafe_load(cbI, 142))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 143))
            cv = _v8splat(unsafe_load(cbI, 143))
            nicv = _v8splat(-unsafe_load(cbI, 143))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 144))
            cv = _v8splat(unsafe_load(cbI, 144))
            nicv = _v8splat(-unsafe_load(cbI, 144))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 9))
            pi = _v8splat(unsafe_load(invI, 9))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 64), nRA)
            _v8store!(_padd(sr, 192), nIA)
            _v8store!(_padd(sr, 320), nRB)
            _v8store!(_padd(sr, 448), nIB)
            sRA = _v8load(_padd(sr, 56))
            sIA = _v8load(_padd(sr, 184))
            sRB = _v8load(_padd(sr, 312))
            sIB = _v8load(_padd(sr, 440))
            ncv = _v8splat(-unsafe_load(cbR, 121))
            cv = _v8splat(unsafe_load(cbI, 121))
            nicv = _v8splat(-unsafe_load(cbI, 121))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 122))
            cv = _v8splat(unsafe_load(cbI, 122))
            nicv = _v8splat(-unsafe_load(cbI, 122))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 123))
            cv = _v8splat(unsafe_load(cbI, 123))
            nicv = _v8splat(-unsafe_load(cbI, 123))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 124))
            cv = _v8splat(unsafe_load(cbI, 124))
            nicv = _v8splat(-unsafe_load(cbI, 124))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 125))
            cv = _v8splat(unsafe_load(cbI, 125))
            nicv = _v8splat(-unsafe_load(cbI, 125))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 126))
            cv = _v8splat(unsafe_load(cbI, 126))
            nicv = _v8splat(-unsafe_load(cbI, 126))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 127))
            cv = _v8splat(unsafe_load(cbI, 127))
            nicv = _v8splat(-unsafe_load(cbI, 127))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 128))
            cv = _v8splat(unsafe_load(cbI, 128))
            nicv = _v8splat(-unsafe_load(cbI, 128))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 8))
            pi = _v8splat(unsafe_load(invI, 8))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 56), nRA)
            _v8store!(_padd(sr, 184), nIA)
            _v8store!(_padd(sr, 312), nRB)
            _v8store!(_padd(sr, 440), nIB)
            sRA = _v8load(_padd(sr, 48))
            sIA = _v8load(_padd(sr, 176))
            sRB = _v8load(_padd(sr, 304))
            sIB = _v8load(_padd(sr, 432))
            ncv = _v8splat(-unsafe_load(cbR, 104))
            cv = _v8splat(unsafe_load(cbI, 104))
            nicv = _v8splat(-unsafe_load(cbI, 104))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 105))
            cv = _v8splat(unsafe_load(cbI, 105))
            nicv = _v8splat(-unsafe_load(cbI, 105))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 106))
            cv = _v8splat(unsafe_load(cbI, 106))
            nicv = _v8splat(-unsafe_load(cbI, 106))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 107))
            cv = _v8splat(unsafe_load(cbI, 107))
            nicv = _v8splat(-unsafe_load(cbI, 107))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 108))
            cv = _v8splat(unsafe_load(cbI, 108))
            nicv = _v8splat(-unsafe_load(cbI, 108))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 109))
            cv = _v8splat(unsafe_load(cbI, 109))
            nicv = _v8splat(-unsafe_load(cbI, 109))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 110))
            cv = _v8splat(unsafe_load(cbI, 110))
            nicv = _v8splat(-unsafe_load(cbI, 110))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 111))
            cv = _v8splat(unsafe_load(cbI, 111))
            nicv = _v8splat(-unsafe_load(cbI, 111))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 112))
            cv = _v8splat(unsafe_load(cbI, 112))
            nicv = _v8splat(-unsafe_load(cbI, 112))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 7))
            pi = _v8splat(unsafe_load(invI, 7))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 48), nRA)
            _v8store!(_padd(sr, 176), nIA)
            _v8store!(_padd(sr, 304), nRB)
            _v8store!(_padd(sr, 432), nIB)
            sRA = _v8load(_padd(sr, 40))
            sIA = _v8load(_padd(sr, 168))
            sRB = _v8load(_padd(sr, 296))
            sIB = _v8load(_padd(sr, 424))
            ncv = _v8splat(-unsafe_load(cbR, 87))
            cv = _v8splat(unsafe_load(cbI, 87))
            nicv = _v8splat(-unsafe_load(cbI, 87))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 88))
            cv = _v8splat(unsafe_load(cbI, 88))
            nicv = _v8splat(-unsafe_load(cbI, 88))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 89))
            cv = _v8splat(unsafe_load(cbI, 89))
            nicv = _v8splat(-unsafe_load(cbI, 89))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 90))
            cv = _v8splat(unsafe_load(cbI, 90))
            nicv = _v8splat(-unsafe_load(cbI, 90))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 91))
            cv = _v8splat(unsafe_load(cbI, 91))
            nicv = _v8splat(-unsafe_load(cbI, 91))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 92))
            cv = _v8splat(unsafe_load(cbI, 92))
            nicv = _v8splat(-unsafe_load(cbI, 92))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 93))
            cv = _v8splat(unsafe_load(cbI, 93))
            nicv = _v8splat(-unsafe_load(cbI, 93))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 94))
            cv = _v8splat(unsafe_load(cbI, 94))
            nicv = _v8splat(-unsafe_load(cbI, 94))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 95))
            cv = _v8splat(unsafe_load(cbI, 95))
            nicv = _v8splat(-unsafe_load(cbI, 95))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 96))
            cv = _v8splat(unsafe_load(cbI, 96))
            nicv = _v8splat(-unsafe_load(cbI, 96))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 6))
            pi = _v8splat(unsafe_load(invI, 6))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 40), nRA)
            _v8store!(_padd(sr, 168), nIA)
            _v8store!(_padd(sr, 296), nRB)
            _v8store!(_padd(sr, 424), nIB)
            sRA = _v8load(_padd(sr, 32))
            sIA = _v8load(_padd(sr, 160))
            sRB = _v8load(_padd(sr, 288))
            sIB = _v8load(_padd(sr, 416))
            ncv = _v8splat(-unsafe_load(cbR, 70))
            cv = _v8splat(unsafe_load(cbI, 70))
            nicv = _v8splat(-unsafe_load(cbI, 70))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 71))
            cv = _v8splat(unsafe_load(cbI, 71))
            nicv = _v8splat(-unsafe_load(cbI, 71))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 72))
            cv = _v8splat(unsafe_load(cbI, 72))
            nicv = _v8splat(-unsafe_load(cbI, 72))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 73))
            cv = _v8splat(unsafe_load(cbI, 73))
            nicv = _v8splat(-unsafe_load(cbI, 73))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 74))
            cv = _v8splat(unsafe_load(cbI, 74))
            nicv = _v8splat(-unsafe_load(cbI, 74))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 75))
            cv = _v8splat(unsafe_load(cbI, 75))
            nicv = _v8splat(-unsafe_load(cbI, 75))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 76))
            cv = _v8splat(unsafe_load(cbI, 76))
            nicv = _v8splat(-unsafe_load(cbI, 76))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 77))
            cv = _v8splat(unsafe_load(cbI, 77))
            nicv = _v8splat(-unsafe_load(cbI, 77))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 78))
            cv = _v8splat(unsafe_load(cbI, 78))
            nicv = _v8splat(-unsafe_load(cbI, 78))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 79))
            cv = _v8splat(unsafe_load(cbI, 79))
            nicv = _v8splat(-unsafe_load(cbI, 79))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 80))
            cv = _v8splat(unsafe_load(cbI, 80))
            nicv = _v8splat(-unsafe_load(cbI, 80))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 5))
            pi = _v8splat(unsafe_load(invI, 5))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 32), nRA)
            _v8store!(_padd(sr, 160), nIA)
            _v8store!(_padd(sr, 288), nRB)
            _v8store!(_padd(sr, 416), nIB)
            sRA = _v8load(_padd(sr, 24))
            sIA = _v8load(_padd(sr, 152))
            sRB = _v8load(_padd(sr, 280))
            sIB = _v8load(_padd(sr, 408))
            ncv = _v8splat(-unsafe_load(cbR, 53))
            cv = _v8splat(unsafe_load(cbI, 53))
            nicv = _v8splat(-unsafe_load(cbI, 53))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 54))
            cv = _v8splat(unsafe_load(cbI, 54))
            nicv = _v8splat(-unsafe_load(cbI, 54))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 55))
            cv = _v8splat(unsafe_load(cbI, 55))
            nicv = _v8splat(-unsafe_load(cbI, 55))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 56))
            cv = _v8splat(unsafe_load(cbI, 56))
            nicv = _v8splat(-unsafe_load(cbI, 56))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 57))
            cv = _v8splat(unsafe_load(cbI, 57))
            nicv = _v8splat(-unsafe_load(cbI, 57))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 58))
            cv = _v8splat(unsafe_load(cbI, 58))
            nicv = _v8splat(-unsafe_load(cbI, 58))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 59))
            cv = _v8splat(unsafe_load(cbI, 59))
            nicv = _v8splat(-unsafe_load(cbI, 59))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 60))
            cv = _v8splat(unsafe_load(cbI, 60))
            nicv = _v8splat(-unsafe_load(cbI, 60))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 61))
            cv = _v8splat(unsafe_load(cbI, 61))
            nicv = _v8splat(-unsafe_load(cbI, 61))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 62))
            cv = _v8splat(unsafe_load(cbI, 62))
            nicv = _v8splat(-unsafe_load(cbI, 62))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 63))
            cv = _v8splat(unsafe_load(cbI, 63))
            nicv = _v8splat(-unsafe_load(cbI, 63))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 64))
            cv = _v8splat(unsafe_load(cbI, 64))
            nicv = _v8splat(-unsafe_load(cbI, 64))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 4))
            pi = _v8splat(unsafe_load(invI, 4))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 24), nRA)
            _v8store!(_padd(sr, 152), nIA)
            _v8store!(_padd(sr, 280), nRB)
            _v8store!(_padd(sr, 408), nIB)
            sRA = _v8load(_padd(sr, 16))
            sIA = _v8load(_padd(sr, 144))
            sRB = _v8load(_padd(sr, 272))
            sIB = _v8load(_padd(sr, 400))
            ncv = _v8splat(-unsafe_load(cbR, 36))
            cv = _v8splat(unsafe_load(cbI, 36))
            nicv = _v8splat(-unsafe_load(cbI, 36))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 37))
            cv = _v8splat(unsafe_load(cbI, 37))
            nicv = _v8splat(-unsafe_load(cbI, 37))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 38))
            cv = _v8splat(unsafe_load(cbI, 38))
            nicv = _v8splat(-unsafe_load(cbI, 38))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 39))
            cv = _v8splat(unsafe_load(cbI, 39))
            nicv = _v8splat(-unsafe_load(cbI, 39))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 40))
            cv = _v8splat(unsafe_load(cbI, 40))
            nicv = _v8splat(-unsafe_load(cbI, 40))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 41))
            cv = _v8splat(unsafe_load(cbI, 41))
            nicv = _v8splat(-unsafe_load(cbI, 41))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 42))
            cv = _v8splat(unsafe_load(cbI, 42))
            nicv = _v8splat(-unsafe_load(cbI, 42))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 43))
            cv = _v8splat(unsafe_load(cbI, 43))
            nicv = _v8splat(-unsafe_load(cbI, 43))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 44))
            cv = _v8splat(unsafe_load(cbI, 44))
            nicv = _v8splat(-unsafe_load(cbI, 44))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 45))
            cv = _v8splat(unsafe_load(cbI, 45))
            nicv = _v8splat(-unsafe_load(cbI, 45))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 46))
            cv = _v8splat(unsafe_load(cbI, 46))
            nicv = _v8splat(-unsafe_load(cbI, 46))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 47))
            cv = _v8splat(unsafe_load(cbI, 47))
            nicv = _v8splat(-unsafe_load(cbI, 47))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 48))
            cv = _v8splat(unsafe_load(cbI, 48))
            nicv = _v8splat(-unsafe_load(cbI, 48))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 3))
            pi = _v8splat(unsafe_load(invI, 3))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 16), nRA)
            _v8store!(_padd(sr, 144), nIA)
            _v8store!(_padd(sr, 272), nRB)
            _v8store!(_padd(sr, 400), nIB)
            sRA = _v8load(_padd(sr, 8))
            sIA = _v8load(_padd(sr, 136))
            sRB = _v8load(_padd(sr, 264))
            sIB = _v8load(_padd(sr, 392))
            ncv = _v8splat(-unsafe_load(cbR, 19))
            cv = _v8splat(unsafe_load(cbI, 19))
            nicv = _v8splat(-unsafe_load(cbI, 19))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 20))
            cv = _v8splat(unsafe_load(cbI, 20))
            nicv = _v8splat(-unsafe_load(cbI, 20))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 21))
            cv = _v8splat(unsafe_load(cbI, 21))
            nicv = _v8splat(-unsafe_load(cbI, 21))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 22))
            cv = _v8splat(unsafe_load(cbI, 22))
            nicv = _v8splat(-unsafe_load(cbI, 22))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 23))
            cv = _v8splat(unsafe_load(cbI, 23))
            nicv = _v8splat(-unsafe_load(cbI, 23))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 24))
            cv = _v8splat(unsafe_load(cbI, 24))
            nicv = _v8splat(-unsafe_load(cbI, 24))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 25))
            cv = _v8splat(unsafe_load(cbI, 25))
            nicv = _v8splat(-unsafe_load(cbI, 25))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 26))
            cv = _v8splat(unsafe_load(cbI, 26))
            nicv = _v8splat(-unsafe_load(cbI, 26))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 27))
            cv = _v8splat(unsafe_load(cbI, 27))
            nicv = _v8splat(-unsafe_load(cbI, 27))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 28))
            cv = _v8splat(unsafe_load(cbI, 28))
            nicv = _v8splat(-unsafe_load(cbI, 28))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 29))
            cv = _v8splat(unsafe_load(cbI, 29))
            nicv = _v8splat(-unsafe_load(cbI, 29))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 30))
            cv = _v8splat(unsafe_load(cbI, 30))
            nicv = _v8splat(-unsafe_load(cbI, 30))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 31))
            cv = _v8splat(unsafe_load(cbI, 31))
            nicv = _v8splat(-unsafe_load(cbI, 31))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 32))
            cv = _v8splat(unsafe_load(cbI, 32))
            nicv = _v8splat(-unsafe_load(cbI, 32))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 2))
            pi = _v8splat(unsafe_load(invI, 2))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 8), nRA)
            _v8store!(_padd(sr, 136), nIA)
            _v8store!(_padd(sr, 264), nRB)
            _v8store!(_padd(sr, 392), nIB)
            sRA = _v8load(_padd(sr, 0))
            sIA = _v8load(_padd(sr, 128))
            sRB = _v8load(_padd(sr, 256))
            sIB = _v8load(_padd(sr, 384))
            ncv = _v8splat(-unsafe_load(cbR, 2))
            cv = _v8splat(unsafe_load(cbI, 2))
            nicv = _v8splat(-unsafe_load(cbI, 2))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 3))
            cv = _v8splat(unsafe_load(cbI, 3))
            nicv = _v8splat(-unsafe_load(cbI, 3))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 4))
            cv = _v8splat(unsafe_load(cbI, 4))
            nicv = _v8splat(-unsafe_load(cbI, 4))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 5))
            cv = _v8splat(unsafe_load(cbI, 5))
            nicv = _v8splat(-unsafe_load(cbI, 5))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 6))
            cv = _v8splat(unsafe_load(cbI, 6))
            nicv = _v8splat(-unsafe_load(cbI, 6))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 7))
            cv = _v8splat(unsafe_load(cbI, 7))
            nicv = _v8splat(-unsafe_load(cbI, 7))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 8))
            cv = _v8splat(unsafe_load(cbI, 8))
            nicv = _v8splat(-unsafe_load(cbI, 8))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 9))
            cv = _v8splat(unsafe_load(cbI, 9))
            nicv = _v8splat(-unsafe_load(cbI, 9))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 10))
            cv = _v8splat(unsafe_load(cbI, 10))
            nicv = _v8splat(-unsafe_load(cbI, 10))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 11))
            cv = _v8splat(unsafe_load(cbI, 11))
            nicv = _v8splat(-unsafe_load(cbI, 11))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 12))
            cv = _v8splat(unsafe_load(cbI, 12))
            nicv = _v8splat(-unsafe_load(cbI, 12))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 13))
            cv = _v8splat(unsafe_load(cbI, 13))
            nicv = _v8splat(-unsafe_load(cbI, 13))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 14))
            cv = _v8splat(unsafe_load(cbI, 14))
            nicv = _v8splat(-unsafe_load(cbI, 14))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 15))
            cv = _v8splat(unsafe_load(cbI, 15))
            nicv = _v8splat(-unsafe_load(cbI, 15))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 16))
            cv = _v8splat(unsafe_load(cbI, 16))
            nicv = _v8splat(-unsafe_load(cbI, 16))
            xRA = _v8load(_padd(sr, 120))
            xIA = _v8load(_padd(sr, 248))
            xRB = _v8load(_padd(sr, 376))
            xIB = _v8load(_padd(sr, 504))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 1))
            pi = _v8splat(unsafe_load(invI, 1))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 0), nRA)
            _v8store!(_padd(sr, 128), nIA)
            _v8store!(_padd(sr, 256), nRB)
            _v8store!(_padd(sr, 384), nIB)
        else
            sRA = _v8load(_padd(sr, 0))
            sIA = _v8load(_padd(sr, 128))
            sRB = _v8load(_padd(sr, 256))
            sIB = _v8load(_padd(sr, 384))
            pr = _v8splat(unsafe_load(invR, 1))
            pi = _v8splat(unsafe_load(invI, 1))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 0), nRA)
            _v8store!(_padd(sr, 128), nIA)
            _v8store!(_padd(sr, 256), nRB)
            _v8store!(_padd(sr, 384), nIB)
            sRA = _v8load(_padd(sr, 8))
            sIA = _v8load(_padd(sr, 136))
            sRB = _v8load(_padd(sr, 264))
            sIB = _v8load(_padd(sr, 392))
            ncv = _v8splat(-unsafe_load(cbR, 17))
            cv = _v8splat(unsafe_load(cbI, 17))
            nicv = _v8splat(-unsafe_load(cbI, 17))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 2))
            pi = _v8splat(unsafe_load(invI, 2))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 8), nRA)
            _v8store!(_padd(sr, 136), nIA)
            _v8store!(_padd(sr, 264), nRB)
            _v8store!(_padd(sr, 392), nIB)
            sRA = _v8load(_padd(sr, 16))
            sIA = _v8load(_padd(sr, 144))
            sRB = _v8load(_padd(sr, 272))
            sIB = _v8load(_padd(sr, 400))
            ncv = _v8splat(-unsafe_load(cbR, 33))
            cv = _v8splat(unsafe_load(cbI, 33))
            nicv = _v8splat(-unsafe_load(cbI, 33))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 34))
            cv = _v8splat(unsafe_load(cbI, 34))
            nicv = _v8splat(-unsafe_load(cbI, 34))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 3))
            pi = _v8splat(unsafe_load(invI, 3))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 16), nRA)
            _v8store!(_padd(sr, 144), nIA)
            _v8store!(_padd(sr, 272), nRB)
            _v8store!(_padd(sr, 400), nIB)
            sRA = _v8load(_padd(sr, 24))
            sIA = _v8load(_padd(sr, 152))
            sRB = _v8load(_padd(sr, 280))
            sIB = _v8load(_padd(sr, 408))
            ncv = _v8splat(-unsafe_load(cbR, 49))
            cv = _v8splat(unsafe_load(cbI, 49))
            nicv = _v8splat(-unsafe_load(cbI, 49))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 50))
            cv = _v8splat(unsafe_load(cbI, 50))
            nicv = _v8splat(-unsafe_load(cbI, 50))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 51))
            cv = _v8splat(unsafe_load(cbI, 51))
            nicv = _v8splat(-unsafe_load(cbI, 51))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 4))
            pi = _v8splat(unsafe_load(invI, 4))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 24), nRA)
            _v8store!(_padd(sr, 152), nIA)
            _v8store!(_padd(sr, 280), nRB)
            _v8store!(_padd(sr, 408), nIB)
            sRA = _v8load(_padd(sr, 32))
            sIA = _v8load(_padd(sr, 160))
            sRB = _v8load(_padd(sr, 288))
            sIB = _v8load(_padd(sr, 416))
            ncv = _v8splat(-unsafe_load(cbR, 65))
            cv = _v8splat(unsafe_load(cbI, 65))
            nicv = _v8splat(-unsafe_load(cbI, 65))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 66))
            cv = _v8splat(unsafe_load(cbI, 66))
            nicv = _v8splat(-unsafe_load(cbI, 66))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 67))
            cv = _v8splat(unsafe_load(cbI, 67))
            nicv = _v8splat(-unsafe_load(cbI, 67))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 68))
            cv = _v8splat(unsafe_load(cbI, 68))
            nicv = _v8splat(-unsafe_load(cbI, 68))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 5))
            pi = _v8splat(unsafe_load(invI, 5))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 32), nRA)
            _v8store!(_padd(sr, 160), nIA)
            _v8store!(_padd(sr, 288), nRB)
            _v8store!(_padd(sr, 416), nIB)
            sRA = _v8load(_padd(sr, 40))
            sIA = _v8load(_padd(sr, 168))
            sRB = _v8load(_padd(sr, 296))
            sIB = _v8load(_padd(sr, 424))
            ncv = _v8splat(-unsafe_load(cbR, 81))
            cv = _v8splat(unsafe_load(cbI, 81))
            nicv = _v8splat(-unsafe_load(cbI, 81))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 82))
            cv = _v8splat(unsafe_load(cbI, 82))
            nicv = _v8splat(-unsafe_load(cbI, 82))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 83))
            cv = _v8splat(unsafe_load(cbI, 83))
            nicv = _v8splat(-unsafe_load(cbI, 83))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 84))
            cv = _v8splat(unsafe_load(cbI, 84))
            nicv = _v8splat(-unsafe_load(cbI, 84))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 85))
            cv = _v8splat(unsafe_load(cbI, 85))
            nicv = _v8splat(-unsafe_load(cbI, 85))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 6))
            pi = _v8splat(unsafe_load(invI, 6))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 40), nRA)
            _v8store!(_padd(sr, 168), nIA)
            _v8store!(_padd(sr, 296), nRB)
            _v8store!(_padd(sr, 424), nIB)
            sRA = _v8load(_padd(sr, 48))
            sIA = _v8load(_padd(sr, 176))
            sRB = _v8load(_padd(sr, 304))
            sIB = _v8load(_padd(sr, 432))
            ncv = _v8splat(-unsafe_load(cbR, 97))
            cv = _v8splat(unsafe_load(cbI, 97))
            nicv = _v8splat(-unsafe_load(cbI, 97))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 98))
            cv = _v8splat(unsafe_load(cbI, 98))
            nicv = _v8splat(-unsafe_load(cbI, 98))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 99))
            cv = _v8splat(unsafe_load(cbI, 99))
            nicv = _v8splat(-unsafe_load(cbI, 99))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 100))
            cv = _v8splat(unsafe_load(cbI, 100))
            nicv = _v8splat(-unsafe_load(cbI, 100))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 101))
            cv = _v8splat(unsafe_load(cbI, 101))
            nicv = _v8splat(-unsafe_load(cbI, 101))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 102))
            cv = _v8splat(unsafe_load(cbI, 102))
            nicv = _v8splat(-unsafe_load(cbI, 102))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 7))
            pi = _v8splat(unsafe_load(invI, 7))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 48), nRA)
            _v8store!(_padd(sr, 176), nIA)
            _v8store!(_padd(sr, 304), nRB)
            _v8store!(_padd(sr, 432), nIB)
            sRA = _v8load(_padd(sr, 56))
            sIA = _v8load(_padd(sr, 184))
            sRB = _v8load(_padd(sr, 312))
            sIB = _v8load(_padd(sr, 440))
            ncv = _v8splat(-unsafe_load(cbR, 113))
            cv = _v8splat(unsafe_load(cbI, 113))
            nicv = _v8splat(-unsafe_load(cbI, 113))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 114))
            cv = _v8splat(unsafe_load(cbI, 114))
            nicv = _v8splat(-unsafe_load(cbI, 114))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 115))
            cv = _v8splat(unsafe_load(cbI, 115))
            nicv = _v8splat(-unsafe_load(cbI, 115))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 116))
            cv = _v8splat(unsafe_load(cbI, 116))
            nicv = _v8splat(-unsafe_load(cbI, 116))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 117))
            cv = _v8splat(unsafe_load(cbI, 117))
            nicv = _v8splat(-unsafe_load(cbI, 117))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 118))
            cv = _v8splat(unsafe_load(cbI, 118))
            nicv = _v8splat(-unsafe_load(cbI, 118))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 119))
            cv = _v8splat(unsafe_load(cbI, 119))
            nicv = _v8splat(-unsafe_load(cbI, 119))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 8))
            pi = _v8splat(unsafe_load(invI, 8))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 56), nRA)
            _v8store!(_padd(sr, 184), nIA)
            _v8store!(_padd(sr, 312), nRB)
            _v8store!(_padd(sr, 440), nIB)
            sRA = _v8load(_padd(sr, 64))
            sIA = _v8load(_padd(sr, 192))
            sRB = _v8load(_padd(sr, 320))
            sIB = _v8load(_padd(sr, 448))
            ncv = _v8splat(-unsafe_load(cbR, 129))
            cv = _v8splat(unsafe_load(cbI, 129))
            nicv = _v8splat(-unsafe_load(cbI, 129))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 130))
            cv = _v8splat(unsafe_load(cbI, 130))
            nicv = _v8splat(-unsafe_load(cbI, 130))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 131))
            cv = _v8splat(unsafe_load(cbI, 131))
            nicv = _v8splat(-unsafe_load(cbI, 131))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 132))
            cv = _v8splat(unsafe_load(cbI, 132))
            nicv = _v8splat(-unsafe_load(cbI, 132))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 133))
            cv = _v8splat(unsafe_load(cbI, 133))
            nicv = _v8splat(-unsafe_load(cbI, 133))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 134))
            cv = _v8splat(unsafe_load(cbI, 134))
            nicv = _v8splat(-unsafe_load(cbI, 134))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 135))
            cv = _v8splat(unsafe_load(cbI, 135))
            nicv = _v8splat(-unsafe_load(cbI, 135))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 136))
            cv = _v8splat(unsafe_load(cbI, 136))
            nicv = _v8splat(-unsafe_load(cbI, 136))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 9))
            pi = _v8splat(unsafe_load(invI, 9))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 64), nRA)
            _v8store!(_padd(sr, 192), nIA)
            _v8store!(_padd(sr, 320), nRB)
            _v8store!(_padd(sr, 448), nIB)
            sRA = _v8load(_padd(sr, 72))
            sIA = _v8load(_padd(sr, 200))
            sRB = _v8load(_padd(sr, 328))
            sIB = _v8load(_padd(sr, 456))
            ncv = _v8splat(-unsafe_load(cbR, 145))
            cv = _v8splat(unsafe_load(cbI, 145))
            nicv = _v8splat(-unsafe_load(cbI, 145))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 146))
            cv = _v8splat(unsafe_load(cbI, 146))
            nicv = _v8splat(-unsafe_load(cbI, 146))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 147))
            cv = _v8splat(unsafe_load(cbI, 147))
            nicv = _v8splat(-unsafe_load(cbI, 147))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 148))
            cv = _v8splat(unsafe_load(cbI, 148))
            nicv = _v8splat(-unsafe_load(cbI, 148))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 149))
            cv = _v8splat(unsafe_load(cbI, 149))
            nicv = _v8splat(-unsafe_load(cbI, 149))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 150))
            cv = _v8splat(unsafe_load(cbI, 150))
            nicv = _v8splat(-unsafe_load(cbI, 150))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 151))
            cv = _v8splat(unsafe_load(cbI, 151))
            nicv = _v8splat(-unsafe_load(cbI, 151))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 152))
            cv = _v8splat(unsafe_load(cbI, 152))
            nicv = _v8splat(-unsafe_load(cbI, 152))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 153))
            cv = _v8splat(unsafe_load(cbI, 153))
            nicv = _v8splat(-unsafe_load(cbI, 153))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 10))
            pi = _v8splat(unsafe_load(invI, 10))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 72), nRA)
            _v8store!(_padd(sr, 200), nIA)
            _v8store!(_padd(sr, 328), nRB)
            _v8store!(_padd(sr, 456), nIB)
            sRA = _v8load(_padd(sr, 80))
            sIA = _v8load(_padd(sr, 208))
            sRB = _v8load(_padd(sr, 336))
            sIB = _v8load(_padd(sr, 464))
            ncv = _v8splat(-unsafe_load(cbR, 161))
            cv = _v8splat(unsafe_load(cbI, 161))
            nicv = _v8splat(-unsafe_load(cbI, 161))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 162))
            cv = _v8splat(unsafe_load(cbI, 162))
            nicv = _v8splat(-unsafe_load(cbI, 162))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 163))
            cv = _v8splat(unsafe_load(cbI, 163))
            nicv = _v8splat(-unsafe_load(cbI, 163))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 164))
            cv = _v8splat(unsafe_load(cbI, 164))
            nicv = _v8splat(-unsafe_load(cbI, 164))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 165))
            cv = _v8splat(unsafe_load(cbI, 165))
            nicv = _v8splat(-unsafe_load(cbI, 165))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 166))
            cv = _v8splat(unsafe_load(cbI, 166))
            nicv = _v8splat(-unsafe_load(cbI, 166))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 167))
            cv = _v8splat(unsafe_load(cbI, 167))
            nicv = _v8splat(-unsafe_load(cbI, 167))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 168))
            cv = _v8splat(unsafe_load(cbI, 168))
            nicv = _v8splat(-unsafe_load(cbI, 168))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 169))
            cv = _v8splat(unsafe_load(cbI, 169))
            nicv = _v8splat(-unsafe_load(cbI, 169))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 170))
            cv = _v8splat(unsafe_load(cbI, 170))
            nicv = _v8splat(-unsafe_load(cbI, 170))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 11))
            pi = _v8splat(unsafe_load(invI, 11))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 80), nRA)
            _v8store!(_padd(sr, 208), nIA)
            _v8store!(_padd(sr, 336), nRB)
            _v8store!(_padd(sr, 464), nIB)
            sRA = _v8load(_padd(sr, 88))
            sIA = _v8load(_padd(sr, 216))
            sRB = _v8load(_padd(sr, 344))
            sIB = _v8load(_padd(sr, 472))
            ncv = _v8splat(-unsafe_load(cbR, 177))
            cv = _v8splat(unsafe_load(cbI, 177))
            nicv = _v8splat(-unsafe_load(cbI, 177))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 178))
            cv = _v8splat(unsafe_load(cbI, 178))
            nicv = _v8splat(-unsafe_load(cbI, 178))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 179))
            cv = _v8splat(unsafe_load(cbI, 179))
            nicv = _v8splat(-unsafe_load(cbI, 179))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 180))
            cv = _v8splat(unsafe_load(cbI, 180))
            nicv = _v8splat(-unsafe_load(cbI, 180))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 181))
            cv = _v8splat(unsafe_load(cbI, 181))
            nicv = _v8splat(-unsafe_load(cbI, 181))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 182))
            cv = _v8splat(unsafe_load(cbI, 182))
            nicv = _v8splat(-unsafe_load(cbI, 182))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 183))
            cv = _v8splat(unsafe_load(cbI, 183))
            nicv = _v8splat(-unsafe_load(cbI, 183))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 184))
            cv = _v8splat(unsafe_load(cbI, 184))
            nicv = _v8splat(-unsafe_load(cbI, 184))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 185))
            cv = _v8splat(unsafe_load(cbI, 185))
            nicv = _v8splat(-unsafe_load(cbI, 185))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 186))
            cv = _v8splat(unsafe_load(cbI, 186))
            nicv = _v8splat(-unsafe_load(cbI, 186))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 187))
            cv = _v8splat(unsafe_load(cbI, 187))
            nicv = _v8splat(-unsafe_load(cbI, 187))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 12))
            pi = _v8splat(unsafe_load(invI, 12))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 88), nRA)
            _v8store!(_padd(sr, 216), nIA)
            _v8store!(_padd(sr, 344), nRB)
            _v8store!(_padd(sr, 472), nIB)
            sRA = _v8load(_padd(sr, 96))
            sIA = _v8load(_padd(sr, 224))
            sRB = _v8load(_padd(sr, 352))
            sIB = _v8load(_padd(sr, 480))
            ncv = _v8splat(-unsafe_load(cbR, 193))
            cv = _v8splat(unsafe_load(cbI, 193))
            nicv = _v8splat(-unsafe_load(cbI, 193))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 194))
            cv = _v8splat(unsafe_load(cbI, 194))
            nicv = _v8splat(-unsafe_load(cbI, 194))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 195))
            cv = _v8splat(unsafe_load(cbI, 195))
            nicv = _v8splat(-unsafe_load(cbI, 195))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 196))
            cv = _v8splat(unsafe_load(cbI, 196))
            nicv = _v8splat(-unsafe_load(cbI, 196))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 197))
            cv = _v8splat(unsafe_load(cbI, 197))
            nicv = _v8splat(-unsafe_load(cbI, 197))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 198))
            cv = _v8splat(unsafe_load(cbI, 198))
            nicv = _v8splat(-unsafe_load(cbI, 198))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 199))
            cv = _v8splat(unsafe_load(cbI, 199))
            nicv = _v8splat(-unsafe_load(cbI, 199))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 200))
            cv = _v8splat(unsafe_load(cbI, 200))
            nicv = _v8splat(-unsafe_load(cbI, 200))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 201))
            cv = _v8splat(unsafe_load(cbI, 201))
            nicv = _v8splat(-unsafe_load(cbI, 201))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 202))
            cv = _v8splat(unsafe_load(cbI, 202))
            nicv = _v8splat(-unsafe_load(cbI, 202))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 203))
            cv = _v8splat(unsafe_load(cbI, 203))
            nicv = _v8splat(-unsafe_load(cbI, 203))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 204))
            cv = _v8splat(unsafe_load(cbI, 204))
            nicv = _v8splat(-unsafe_load(cbI, 204))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 13))
            pi = _v8splat(unsafe_load(invI, 13))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 96), nRA)
            _v8store!(_padd(sr, 224), nIA)
            _v8store!(_padd(sr, 352), nRB)
            _v8store!(_padd(sr, 480), nIB)
            sRA = _v8load(_padd(sr, 104))
            sIA = _v8load(_padd(sr, 232))
            sRB = _v8load(_padd(sr, 360))
            sIB = _v8load(_padd(sr, 488))
            ncv = _v8splat(-unsafe_load(cbR, 209))
            cv = _v8splat(unsafe_load(cbI, 209))
            nicv = _v8splat(-unsafe_load(cbI, 209))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 210))
            cv = _v8splat(unsafe_load(cbI, 210))
            nicv = _v8splat(-unsafe_load(cbI, 210))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 211))
            cv = _v8splat(unsafe_load(cbI, 211))
            nicv = _v8splat(-unsafe_load(cbI, 211))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 212))
            cv = _v8splat(unsafe_load(cbI, 212))
            nicv = _v8splat(-unsafe_load(cbI, 212))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 213))
            cv = _v8splat(unsafe_load(cbI, 213))
            nicv = _v8splat(-unsafe_load(cbI, 213))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 214))
            cv = _v8splat(unsafe_load(cbI, 214))
            nicv = _v8splat(-unsafe_load(cbI, 214))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 215))
            cv = _v8splat(unsafe_load(cbI, 215))
            nicv = _v8splat(-unsafe_load(cbI, 215))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 216))
            cv = _v8splat(unsafe_load(cbI, 216))
            nicv = _v8splat(-unsafe_load(cbI, 216))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 217))
            cv = _v8splat(unsafe_load(cbI, 217))
            nicv = _v8splat(-unsafe_load(cbI, 217))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 218))
            cv = _v8splat(unsafe_load(cbI, 218))
            nicv = _v8splat(-unsafe_load(cbI, 218))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 219))
            cv = _v8splat(unsafe_load(cbI, 219))
            nicv = _v8splat(-unsafe_load(cbI, 219))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 220))
            cv = _v8splat(unsafe_load(cbI, 220))
            nicv = _v8splat(-unsafe_load(cbI, 220))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 221))
            cv = _v8splat(unsafe_load(cbI, 221))
            nicv = _v8splat(-unsafe_load(cbI, 221))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 14))
            pi = _v8splat(unsafe_load(invI, 14))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 104), nRA)
            _v8store!(_padd(sr, 232), nIA)
            _v8store!(_padd(sr, 360), nRB)
            _v8store!(_padd(sr, 488), nIB)
            sRA = _v8load(_padd(sr, 112))
            sIA = _v8load(_padd(sr, 240))
            sRB = _v8load(_padd(sr, 368))
            sIB = _v8load(_padd(sr, 496))
            ncv = _v8splat(-unsafe_load(cbR, 225))
            cv = _v8splat(unsafe_load(cbI, 225))
            nicv = _v8splat(-unsafe_load(cbI, 225))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 226))
            cv = _v8splat(unsafe_load(cbI, 226))
            nicv = _v8splat(-unsafe_load(cbI, 226))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 227))
            cv = _v8splat(unsafe_load(cbI, 227))
            nicv = _v8splat(-unsafe_load(cbI, 227))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 228))
            cv = _v8splat(unsafe_load(cbI, 228))
            nicv = _v8splat(-unsafe_load(cbI, 228))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 229))
            cv = _v8splat(unsafe_load(cbI, 229))
            nicv = _v8splat(-unsafe_load(cbI, 229))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 230))
            cv = _v8splat(unsafe_load(cbI, 230))
            nicv = _v8splat(-unsafe_load(cbI, 230))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 231))
            cv = _v8splat(unsafe_load(cbI, 231))
            nicv = _v8splat(-unsafe_load(cbI, 231))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 232))
            cv = _v8splat(unsafe_load(cbI, 232))
            nicv = _v8splat(-unsafe_load(cbI, 232))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 233))
            cv = _v8splat(unsafe_load(cbI, 233))
            nicv = _v8splat(-unsafe_load(cbI, 233))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 234))
            cv = _v8splat(unsafe_load(cbI, 234))
            nicv = _v8splat(-unsafe_load(cbI, 234))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 235))
            cv = _v8splat(unsafe_load(cbI, 235))
            nicv = _v8splat(-unsafe_load(cbI, 235))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 236))
            cv = _v8splat(unsafe_load(cbI, 236))
            nicv = _v8splat(-unsafe_load(cbI, 236))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 237))
            cv = _v8splat(unsafe_load(cbI, 237))
            nicv = _v8splat(-unsafe_load(cbI, 237))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 238))
            cv = _v8splat(unsafe_load(cbI, 238))
            nicv = _v8splat(-unsafe_load(cbI, 238))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 15))
            pi = _v8splat(unsafe_load(invI, 15))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 112), nRA)
            _v8store!(_padd(sr, 240), nIA)
            _v8store!(_padd(sr, 368), nRB)
            _v8store!(_padd(sr, 496), nIB)
            sRA = _v8load(_padd(sr, 120))
            sIA = _v8load(_padd(sr, 248))
            sRB = _v8load(_padd(sr, 376))
            sIB = _v8load(_padd(sr, 504))
            ncv = _v8splat(-unsafe_load(cbR, 241))
            cv = _v8splat(unsafe_load(cbI, 241))
            nicv = _v8splat(-unsafe_load(cbI, 241))
            xRA = _v8load(_padd(sr, 0))
            xIA = _v8load(_padd(sr, 128))
            xRB = _v8load(_padd(sr, 256))
            xIB = _v8load(_padd(sr, 384))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 242))
            cv = _v8splat(unsafe_load(cbI, 242))
            nicv = _v8splat(-unsafe_load(cbI, 242))
            xRA = _v8load(_padd(sr, 8))
            xIA = _v8load(_padd(sr, 136))
            xRB = _v8load(_padd(sr, 264))
            xIB = _v8load(_padd(sr, 392))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 243))
            cv = _v8splat(unsafe_load(cbI, 243))
            nicv = _v8splat(-unsafe_load(cbI, 243))
            xRA = _v8load(_padd(sr, 16))
            xIA = _v8load(_padd(sr, 144))
            xRB = _v8load(_padd(sr, 272))
            xIB = _v8load(_padd(sr, 400))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 244))
            cv = _v8splat(unsafe_load(cbI, 244))
            nicv = _v8splat(-unsafe_load(cbI, 244))
            xRA = _v8load(_padd(sr, 24))
            xIA = _v8load(_padd(sr, 152))
            xRB = _v8load(_padd(sr, 280))
            xIB = _v8load(_padd(sr, 408))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 245))
            cv = _v8splat(unsafe_load(cbI, 245))
            nicv = _v8splat(-unsafe_load(cbI, 245))
            xRA = _v8load(_padd(sr, 32))
            xIA = _v8load(_padd(sr, 160))
            xRB = _v8load(_padd(sr, 288))
            xIB = _v8load(_padd(sr, 416))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 246))
            cv = _v8splat(unsafe_load(cbI, 246))
            nicv = _v8splat(-unsafe_load(cbI, 246))
            xRA = _v8load(_padd(sr, 40))
            xIA = _v8load(_padd(sr, 168))
            xRB = _v8load(_padd(sr, 296))
            xIB = _v8load(_padd(sr, 424))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 247))
            cv = _v8splat(unsafe_load(cbI, 247))
            nicv = _v8splat(-unsafe_load(cbI, 247))
            xRA = _v8load(_padd(sr, 48))
            xIA = _v8load(_padd(sr, 176))
            xRB = _v8load(_padd(sr, 304))
            xIB = _v8load(_padd(sr, 432))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 248))
            cv = _v8splat(unsafe_load(cbI, 248))
            nicv = _v8splat(-unsafe_load(cbI, 248))
            xRA = _v8load(_padd(sr, 56))
            xIA = _v8load(_padd(sr, 184))
            xRB = _v8load(_padd(sr, 312))
            xIB = _v8load(_padd(sr, 440))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 249))
            cv = _v8splat(unsafe_load(cbI, 249))
            nicv = _v8splat(-unsafe_load(cbI, 249))
            xRA = _v8load(_padd(sr, 64))
            xIA = _v8load(_padd(sr, 192))
            xRB = _v8load(_padd(sr, 320))
            xIB = _v8load(_padd(sr, 448))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 250))
            cv = _v8splat(unsafe_load(cbI, 250))
            nicv = _v8splat(-unsafe_load(cbI, 250))
            xRA = _v8load(_padd(sr, 72))
            xIA = _v8load(_padd(sr, 200))
            xRB = _v8load(_padd(sr, 328))
            xIB = _v8load(_padd(sr, 456))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 251))
            cv = _v8splat(unsafe_load(cbI, 251))
            nicv = _v8splat(-unsafe_load(cbI, 251))
            xRA = _v8load(_padd(sr, 80))
            xIA = _v8load(_padd(sr, 208))
            xRB = _v8load(_padd(sr, 336))
            xIB = _v8load(_padd(sr, 464))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 252))
            cv = _v8splat(unsafe_load(cbI, 252))
            nicv = _v8splat(-unsafe_load(cbI, 252))
            xRA = _v8load(_padd(sr, 88))
            xIA = _v8load(_padd(sr, 216))
            xRB = _v8load(_padd(sr, 344))
            xIB = _v8load(_padd(sr, 472))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 253))
            cv = _v8splat(unsafe_load(cbI, 253))
            nicv = _v8splat(-unsafe_load(cbI, 253))
            xRA = _v8load(_padd(sr, 96))
            xIA = _v8load(_padd(sr, 224))
            xRB = _v8load(_padd(sr, 352))
            xIB = _v8load(_padd(sr, 480))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 254))
            cv = _v8splat(unsafe_load(cbI, 254))
            nicv = _v8splat(-unsafe_load(cbI, 254))
            xRA = _v8load(_padd(sr, 104))
            xIA = _v8load(_padd(sr, 232))
            xRB = _v8load(_padd(sr, 360))
            xIB = _v8load(_padd(sr, 488))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            ncv = _v8splat(-unsafe_load(cbR, 255))
            cv = _v8splat(unsafe_load(cbI, 255))
            nicv = _v8splat(-unsafe_load(cbI, 255))
            xRA = _v8load(_padd(sr, 112))
            xIA = _v8load(_padd(sr, 240))
            xRB = _v8load(_padd(sr, 368))
            xIB = _v8load(_padd(sr, 496))
            sRA = _v8fmadd(ncv, xRA, sRA)
            sRB = _v8fmadd(ncv, xRB, sRB)
            sIA = _v8fmadd(ncv, xIA, sIA)
            sIB = _v8fmadd(ncv, xIB, sIB)
            sRA = _v8fmadd(cv, xIA, sRA)
            sRB = _v8fmadd(cv, xIB, sRB)
            sIA = _v8fmadd(nicv, xRA, sIA)
            sIB = _v8fmadd(nicv, xRB, sIB)
            pr = _v8splat(unsafe_load(invR, 16))
            pi = _v8splat(unsafe_load(invI, 16))
            nRA = _v8add(_v8mul(pr, sRA), _v8mul(pi, sIA))
            nIA = _v8sub(_v8mul(pr, sIA), _v8mul(pi, sRA))
            nRB = _v8add(_v8mul(pr, sRB), _v8mul(pi, sIB))
            nIB = _v8sub(_v8mul(pr, sIB), _v8mul(pi, sRB))
            _v8store!(_padd(sr, 120), nRA)
            _v8store!(_padd(sr, 248), nIA)
            _v8store!(_padd(sr, 376), nRB)
            _v8store!(_padd(sr, 504), nIB)
        end
        rowout = _padd(X, (r + 0) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 0 + c * 8 + 0 + 1)
            im = unsafe_load(sr, 128 + c * 8 + 0 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 1) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 0 + c * 8 + 1 + 1)
            im = unsafe_load(sr, 128 + c * 8 + 1 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 2) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 0 + c * 8 + 2 + 1)
            im = unsafe_load(sr, 128 + c * 8 + 2 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 3) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 0 + c * 8 + 3 + 1)
            im = unsafe_load(sr, 128 + c * 8 + 3 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 4) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 0 + c * 8 + 4 + 1)
            im = unsafe_load(sr, 128 + c * 8 + 4 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 5) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 0 + c * 8 + 5 + 1)
            im = unsafe_load(sr, 128 + c * 8 + 5 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 6) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 0 + c * 8 + 6 + 1)
            im = unsafe_load(sr, 128 + c * 8 + 6 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 7) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 0 + c * 8 + 7 + 1)
            im = unsafe_load(sr, 128 + c * 8 + 7 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 8) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 256 + c * 8 + 0 + 1)
            im = unsafe_load(sr, 384 + c * 8 + 0 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 9) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 256 + c * 8 + 1 + 1)
            im = unsafe_load(sr, 384 + c * 8 + 1 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 10) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 256 + c * 8 + 2 + 1)
            im = unsafe_load(sr, 384 + c * 8 + 2 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 11) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 256 + c * 8 + 3 + 1)
            im = unsafe_load(sr, 384 + c * 8 + 3 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 12) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 256 + c * 8 + 4 + 1)
            im = unsafe_load(sr, 384 + c * 8 + 4 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 13) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 256 + c * 8 + 5 + 1)
            im = unsafe_load(sr, 384 + c * 8 + 5 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 14) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 256 + c * 8 + 6 + 1)
            im = unsafe_load(sr, 384 + c * 8 + 6 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        rowout = _padd(X, (r + 15) * ldx + c0)
        for c in 0:15
            re = unsafe_load(sr, 256 + c * 8 + 7 + 1)
            im = unsafe_load(sr, 384 + c * 8 + 7 + 1)
            unsafe_store!(rowout, ComplexF32(re, im), c + 1)
        end
        r += 16
    end
    while r < m
        xrow = _padd(X, r * ldx + c0)
        if !upper
            cc = 15
            while cc >= 0
                s = unsafe_load(xrow, cc + 1)
                q = cc + 1
                while q < 16
                    cr = unsafe_load(cbR, cc * 16 + q + 1)
                    ci = unsafe_load(cbI, cc * 16 + q + 1)
                    s -= ComplexF32(cr, ci) * unsafe_load(xrow, q + 1)
                    q += 1
                end
                pr = unsafe_load(invR, cc + 1)
                pi = unsafe_load(invI, cc + 1)
                s = ComplexF32(pr * real(s) + pi * imag(s), pr * imag(s) - pi * real(s))
                unsafe_store!(xrow, s, cc + 1)
                cc -= 1
            end
        else
            for cc in 0:15
                s = unsafe_load(xrow, cc + 1)
                for q in 0:(cc - 1)
                    cr = unsafe_load(cbR, cc * 16 + q + 1)
                    ci = unsafe_load(cbI, cc * 16 + q + 1)
                    s -= ComplexF32(cr, ci) * unsafe_load(xrow, q + 1)
                end
                pr = unsafe_load(invR, cc + 1)
                pi = unsafe_load(invI, cc + 1)
                s = ComplexF32(pr * real(s) + pi * imag(s), pr * imag(s) - pi * real(s))
                unsafe_store!(xrow, s, cc + 1)
            end
        end
        r += 1
    end
    return nothing
end

function _trsm_right_diag_block!(
    ::Type{T},
    A::Ptr{T},
    lda::Int,
    X::Ptr{T},
    ldx::Int,
    m::Int,
    c0::Int,
    jb::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    scratch::Ptr{T},
) where {T}
    if jb == 16
        if T === Float64
            _trsm_right_fixed16_f64!(A, lda, X, ldx, m, c0, tr, cj, unit, upper, scratch)
            return nothing
        elseif T === Float32
            _trsm_right_fixed16_f32!(A, lda, X, ldx, m, c0, tr, cj, unit, upper, scratch)
            return nothing
        elseif T === ComplexF64
            _trsm_right_fixed16_cplx_f64!(
                T, A, lda, X, ldx, m, c0, tr, cj, unit, upper, scratch
            )
            return nothing
        elseif T === ComplexF32
            _trsm_right_fixed16_cplx_f32!(
                T, A, lda, X, ldx, m, c0, tr, cj, unit, upper, scratch
            )
            return nothing
        end
    end
    if T === Float64
        _trsm_right_diag_real!(T, A, lda, X, ldx, m, c0, jb, tr, cj, unit, upper, scratch)
    elseif T === Float32
        _trsm_right_diag_real!(T, A, lda, X, ldx, m, c0, jb, tr, cj, unit, upper, scratch)
    elseif T === ComplexF64
        _trsm_right_diag_cplx!(T, A, lda, X, ldx, m, c0, jb, tr, cj, unit, upper, scratch)
    elseif T === ComplexF32
        _trsm_right_diag_cplx!(T, A, lda, X, ldx, m, c0, jb, tr, cj, unit, upper, scratch)
    else
        _trsm_right_diag_scalar!(T, A, lda, X, ldx, m, c0, jb, tr, cj, unit, upper)
    end
    return nothing
end

function _trsm_right_diag_scalar!(
    ::Type{T},
    A::Ptr{T},
    lda::Int,
    X::Ptr{T},
    ldx::Int,
    m::Int,
    c0::Int,
    jb::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
) where {T}
    @inbounds for r in 0:(m - 1)
        xrow = _padd(X, r * ldx + c0)
        if !upper
            c = jb - 1
            while c >= 0
                s = unsafe_load(xrow, c + 1)
                for q in (c + 1):(jb - 1)
                    coeff = _tri_elem_ptr(T, A, lda, c0 + q, c0 + c, tr, cj, unit)
                    s -= coeff * unsafe_load(xrow, q + 1)
                end
                if !unit
                    d = _tri_elem_ptr(T, A, lda, c0 + c, c0 + c, tr, cj, false)
                    s /= d
                end
                unsafe_store!(xrow, s, c + 1)
                c -= 1
            end
        else
            for c in 0:(jb - 1)
                s = unsafe_load(xrow, c + 1)
                for q in 0:(c - 1)
                    coeff = _tri_elem_ptr(T, A, lda, c0 + q, c0 + c, tr, cj, unit)
                    s -= coeff * unsafe_load(xrow, q + 1)
                end
                if !unit
                    d = _tri_elem_ptr(T, A, lda, c0 + c, c0 + c, tr, cj, false)
                    s /= d
                end
                unsafe_store!(xrow, s, c + 1)
            end
        end
    end
    return nothing
end

function _trsm_left_blocked!(
    ::Type{T},
    A::Ptr{T},
    lda::Int,
    X::Ptr{T},
    ldx::Int,
    m::Int,
    nrhs::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    ap::Ptr{T},
    bp::Ptr{T},
    bcols::Int=_nc(T),
    unt::Int=1,
) where {T}
    nb = NB_TRSM
    if !upper
        j0 = 0
        while j0 < m
            jb = min(nb, m - j0)
            _trsm_left_diag_block!(T, A, lda, X, ldx, j0, jb, nrhs, tr, cj, unit, upper, bp)
            k0 = j0 + jb
            if k0 < m
                ptr, ptr_tr, ptr_cj = _tri_block_left(T, A, lda, k0, j0, tr, cj)
                _gemm_update!(
                    T,
                    _padd(X, k0 * ldx),
                    ldx,
                    ptr,
                    lda,
                    ptr_tr,
                    ptr_cj,
                    _padd(X, j0 * ldx),
                    ldx,
                    false,
                    false,
                    m - k0,
                    nrhs,
                    jb,
                    -one(T),
                    ap,
                    bp,
                    unt,
                    bcols,
                )
            end
            j0 += jb
        end
    else
        j2 = m
        while j2 > 0
            j0 = max(0, j2 - nb)
            jb = j2 - j0
            _trsm_left_diag_block!(T, A, lda, X, ldx, j0, jb, nrhs, tr, cj, unit, upper, bp)
            if j0 > 0
                ptr, ptr_tr, ptr_cj = _tri_block_left(T, A, lda, 0, j0, tr, cj)
                _gemm_update!(
                    T,
                    X,
                    ldx,
                    ptr,
                    lda,
                    ptr_tr,
                    ptr_cj,
                    _padd(X, j0 * ldx),
                    ldx,
                    false,
                    false,
                    j0,
                    nrhs,
                    jb,
                    -one(T),
                    ap,
                    bp,
                    unt,
                    bcols,
                )
            end
            j2 = j0
        end
    end
    return nothing
end

function _trsm_left_rec!(
    ::Type{T},
    A::Ptr{T},
    lda::Int,
    X::Ptr{T},
    ldx::Int,
    m::Int,
    nrhs::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    ap::Ptr{T},
    bp::Ptr{T},
    bcols::Int=_nc(T),
    unt::Int=1,
) where {T}
    if m <= TRSM_REC_MIN
        return _trsm_left_blocked!(
            T, A, lda, X, ldx, m, nrhs, tr, cj, unit, upper, ap, bp, bcols, unt
        )
    end
    h = _blk_split(m)
    if !upper
        _trsm_left_rec!(T, A, lda, X, ldx, h, nrhs, tr, cj, unit, upper, ap, bp, bcols, unt)
        ptr, ptr_tr, ptr_cj = _tri_block_left(T, A, lda, h, 0, tr, cj)
        _gemm_update!(
            T,
            _padd(X, h * ldx),
            ldx,
            ptr,
            lda,
            ptr_tr,
            ptr_cj,
            X,
            ldx,
            false,
            false,
            m - h,
            nrhs,
            h,
            -one(T),
            ap,
            bp,
            unt,
            bcols,
        )
        _trsm_left_rec!(
            T,
            _padd(A, h * lda + h),
            lda,
            _padd(X, h * ldx),
            ldx,
            m - h,
            nrhs,
            tr,
            cj,
            unit,
            upper,
            ap,
            bp,
            bcols,
            unt,
        )
    else
        _trsm_left_rec!(
            T,
            _padd(A, h * lda + h),
            lda,
            _padd(X, h * ldx),
            ldx,
            m - h,
            nrhs,
            tr,
            cj,
            unit,
            upper,
            ap,
            bp,
            bcols,
            unt,
        )
        ptr, ptr_tr, ptr_cj = _tri_block_left(T, A, lda, 0, h, tr, cj)
        _gemm_update!(
            T,
            X,
            ldx,
            ptr,
            lda,
            ptr_tr,
            ptr_cj,
            _padd(X, h * ldx),
            ldx,
            false,
            false,
            h,
            nrhs,
            m - h,
            -one(T),
            ap,
            bp,
            unt,
            bcols,
        )
        _trsm_left_rec!(T, A, lda, X, ldx, h, nrhs, tr, cj, unit, upper, ap, bp, bcols, unt)
    end
    return nothing
end

function _trsm_right_blocked!(
    ::Type{T},
    A::Ptr{T},
    lda::Int,
    X::Ptr{T},
    ldx::Int,
    m::Int,
    n::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    ap::Ptr{T},
    bp::Ptr{T},
    bcols::Int=_nc(T),
    unt::Int=1,
) where {T}
    nb = NB_TRSM_R
    if !upper
        jb_end = n
        while jb_end > 0
            j0 = max(0, jb_end - nb)
            jb = jb_end - j0
            _trsm_right_diag_block!(T, A, lda, X, ldx, m, j0, jb, tr, cj, unit, upper, bp)
            if j0 > 0
                ptr, ptr_tr, ptr_cj = _tri_block_right(T, A, lda, j0, 0, tr, cj)
                _gemm_update!(
                    T,
                    X,
                    ldx,
                    _padd(X, j0),
                    ldx,
                    false,
                    false,
                    ptr,
                    lda,
                    ptr_tr,
                    ptr_cj,
                    m,
                    j0,
                    jb,
                    -one(T),
                    ap,
                    bp,
                    unt,
                    bcols,
                )
            end
            jb_end = j0
        end
    else
        j0 = 0
        while j0 < n
            jb = min(nb, n - j0)
            _trsm_right_diag_block!(T, A, lda, X, ldx, m, j0, jb, tr, cj, unit, upper, bp)
            if j0 + jb < n
                ptr, ptr_tr, ptr_cj = _tri_block_right(T, A, lda, j0, j0 + jb, tr, cj)
                _gemm_update!(
                    T,
                    _padd(X, j0 + jb),
                    ldx,
                    _padd(X, j0),
                    ldx,
                    false,
                    false,
                    ptr,
                    lda,
                    ptr_tr,
                    ptr_cj,
                    m,
                    n - j0 - jb,
                    jb,
                    -one(T),
                    ap,
                    bp,
                    unt,
                    bcols,
                )
            end
            j0 += jb
        end
    end
    return nothing
end

function _trsm_right_rec!(
    ::Type{T},
    A::Ptr{T},
    lda::Int,
    X::Ptr{T},
    ldx::Int,
    m::Int,
    n::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    ap::Ptr{T},
    bp::Ptr{T},
    bcols::Int=_nc(T),
    unt::Int=1,
) where {T}
    if n <= TRSM_REC_MIN
        return _trsm_right_blocked!(
            T, A, lda, X, ldx, m, n, tr, cj, unit, upper, ap, bp, bcols, unt
        )
    end
    h = _blk_split(n)
    if !upper
        _trsm_right_rec!(
            T,
            _padd(A, h * lda + h),
            lda,
            _padd(X, h),
            ldx,
            m,
            n - h,
            tr,
            cj,
            unit,
            upper,
            ap,
            bp,
            bcols,
            unt,
        )
        ptr, ptr_tr, ptr_cj = _tri_block_right(T, A, lda, h, 0, tr, cj)
        _gemm_update!(
            T,
            X,
            ldx,
            _padd(X, h),
            ldx,
            false,
            false,
            ptr,
            lda,
            ptr_tr,
            ptr_cj,
            m,
            h,
            n - h,
            -one(T),
            ap,
            bp,
            unt,
            bcols,
        )
        _trsm_right_rec!(T, A, lda, X, ldx, m, h, tr, cj, unit, upper, ap, bp, bcols, unt)
    else
        _trsm_right_rec!(T, A, lda, X, ldx, m, h, tr, cj, unit, upper, ap, bp, bcols, unt)
        ptr, ptr_tr, ptr_cj = _tri_block_right(T, A, lda, 0, h, tr, cj)
        _gemm_update!(
            T,
            _padd(X, h),
            ldx,
            X,
            ldx,
            false,
            false,
            ptr,
            lda,
            ptr_tr,
            ptr_cj,
            m,
            n - h,
            h,
            -one(T),
            ap,
            bp,
            unt,
            bcols,
        )
        _trsm_right_rec!(
            T,
            _padd(A, h * lda + h),
            lda,
            _padd(X, h),
            ldx,
            m,
            n - h,
            tr,
            cj,
            unit,
            upper,
            ap,
            bp,
            bcols,
            unt,
        )
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Public GEMM
# ---------------------------------------------------------------------------

@inline function gemm!(
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    B::AbstractVector{T},
    ldb::Integer,
    m::Integer,
    n::Integer,
    k::Integer,
    alpha=one(T),
    beta=zero(T);
    transa::Char='N',
    transb::Char='N',
    threads::Integer=1,
) where {T}
    mi, ni, ki = Int(m), Int(n), Int(k)
    lci, lai, lbi = Int(ldc), Int(lda), Int(ldb)
    ta = _trans_code(transa)
    tb = _trans_code(transb)
    _check_gemm_trans(C, lci, A, lai, B, lbi, mi, ni, ki, ta, tb)
    a = T(alpha)
    b = T(beta)
    nt = _resolve_threads(ws, threads)
    atr, acj = _trans_flags(ta)
    btr, bcj = _trans_flags(tb)
    return _gemm_core!(ws, C, lci, A, lai, atr, acj, B, lbi, btr, bcj, mi, ni, ki, a, b, nt)
end

# ---------------------------------------------------------------------------
# Direct (unpacked) small/medium GEMM for real SIMD scalars
# ---------------------------------------------------------------------------
# Packing and the pre-scale pass dominate at small sizes, so these read A and
# B directly with register tiles (4×12 f64, 6×16 f32 on AVX2) and apply beta
# while storing; transposed B is copied to the workspace in small blocks.

@inline _dgemm_a(::Val{false}, a::Ptr{T}, lda::Int, i::Int, p::Int) where {T} =
    unsafe_load(_padd(a, i * lda + p))
@inline _dgemm_a(::Val{true}, a::Ptr{T}, lda::Int, i::Int, p::Int) where {T} =
    unsafe_load(_padd(a, p * lda + i))

@inline _dgemm_splat(x::Float64) = _v4splat(x)
@inline _dgemm_splat(x::Float32) = _v8splat(x)
@inline _dgemm_fmadd(a::NTuple{4,Float64}, b::NTuple{4,Float64}, c::NTuple{4,Float64}) =
    _v4fmadd(a, b, c)
@inline _dgemm_fmadd(a::NTuple{8,Float32}, b::NTuple{8,Float32}, c::NTuple{8,Float32}) =
    _v8fmadd(a, b, c)
@inline _dgemm_broadcast_fma(x::T, v::NTuple{N,T}, c::NTuple{N,T}) where {N,T} =
    _dgemm_fmadd(_dgemm_splat(x), v, c)

@inline function _dgemm_store_one!(c::Ptr{T}, idx::Int, s::T, beta::T) where {T}
    p = _padd(c, idx)
    old = iszero(beta) ? zero(T) : (isone(beta) ? unsafe_load(p) : beta * unsafe_load(p))
    unsafe_store!(p, old + s)
    return nothing
end

@inline function _direct_gemm_bn!(
    ::Type{T},
    c::Ptr{T},
    ldc::Int,
    a::Ptr{T},
    lda::Int,
    b::Ptr{T},
    ldb::Int,
    m::Int,
    n::Int,
    k::Int,
    alpha::T,
    beta::T,
    ::Val{ATR},
) where {T,ATR}
    if alpha == one(T)
        if T === Float64
            if _HAS_AVX512[]
                _direct_bn_f64_avx512!(
                    c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, Val(ATR), Val(true)
                )
            else
                _direct_bn_f64!(
                    c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, Val(ATR), Val(true)
                )
            end
        else
            if _HAS_AVX512[]
                _direct_bn_f32_avx512!(
                    c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, Val(ATR), Val(true)
                )
            else
                _direct_bn_f32!(
                    c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, Val(ATR), Val(true)
                )
            end
        end
    else
        if T === Float64
            if _HAS_AVX512[]
                _direct_bn_f64_avx512!(
                    c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, Val(ATR), Val(false)
                )
            else
                _direct_bn_f64!(
                    c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, Val(ATR), Val(false)
                )
            end
        else
            if _HAS_AVX512[]
                _direct_bn_f32_avx512!(
                    c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, Val(ATR), Val(false)
                )
            else
                _direct_bn_f32!(
                    c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, Val(ATR), Val(false)
                )
            end
        end
    end
    return nothing
end

@noinline function _direct_bn_f64_scalar!(
    c::Ptr{Float64},
    ldc::Int,
    a::Ptr{Float64},
    lda::Int,
    b::Ptr{Float64},
    ldb::Int,
    m::Int,
    k::Int,
    nc::Int,
    alpha::Float64,
    beta::Float64,
    ::Val{ATR},
    ::Val{AONE},
) where {ATR,AONE}
    jj = 0
    while jj < nc
        i = 0
        while i < m
            s = zero(Float64)
            kk = 0
            while kk < k
                av = _dgemm_a(Val(ATR), a, lda, i, kk)
                if !AONE
                    av *= alpha
                end
                s = _fmac(av, unsafe_load(_padd(b, kk * ldb + jj)), s)
                kk += 1
            end
            _dgemm_store_one!(c, i * ldc + jj, s, beta)
            i += 1
        end
        jj += 1
    end
    return nothing
end

@noinline function _direct_bn_f32_scalar!(
    c::Ptr{Float32},
    ldc::Int,
    a::Ptr{Float32},
    lda::Int,
    b::Ptr{Float32},
    ldb::Int,
    m::Int,
    k::Int,
    nc::Int,
    alpha::Float32,
    beta::Float32,
    ::Val{ATR},
    ::Val{AONE},
) where {ATR,AONE}
    jj = 0
    while jj < nc
        i = 0
        while i < m
            s = zero(Float32)
            kk = 0
            while kk < k
                av = _dgemm_a(Val(ATR), a, lda, i, kk)
                if !AONE
                    av *= alpha
                end
                s = _fmac(av, unsafe_load(_padd(b, kk * ldb + jj)), s)
                kk += 1
            end
            _dgemm_store_one!(c, i * ldc + jj, s, beta)
            i += 1
        end
        jj += 1
    end
    return nothing
end

# Register-tiled row kernels: one loop per row-block size, with k unrolled
# explicitly by four. Accumulation stays in k order with fused multiply-add,
# so results do not depend on thread partitioning or column-block width.
function _direct_row_loop_expr(
    ::Type{T}, MR::Int, NV::Int, atr::Bool, aone::Bool, tag::Symbol, final::Bool
) where {T}
    VW = T === Float64 ? 4 : 8
    U = 4
    acc(r, q) = Symbol(:c_, tag, :_, r, :_, q)
    function body_expr(kexpr, btag)
        ex = Expr[]
        for q in 0:(NV - 1)
            push!(
                ex,
                :(
                    $(Symbol(:b_, tag, :_, btag, :_, q)) = _vload(
                        Val($VW), _padd(b, $(kexpr) * ldb + $(q * VW))
                    )
                ),
            )
        end
        for r in 0:(MR - 1)
            av = Symbol(:a_, tag, :_, btag, :_, r)
            push!(ex, :($av = _dgemm_a(Val($atr), a, lda, row0 + $r, $(kexpr))))
            if !aone
                push!(ex, :($av *= alpha))
            end
            for q in 0:(NV - 1)
                push!(
                    ex,
                    :(
                        $(acc(r, q)) = _dgemm_broadcast_fma(
                            $av, $(Symbol(:b_, tag, :_, btag, :_, q)), $(acc(r, q))
                        )
                    ),
                )
            end
        end
        return ex
    end
    init = Expr[]
    push!(init, :(z = _vzero(Val($VW), $T)))
    for r in 0:(MR - 1), q in 0:(NV - 1)
        push!(init, :($(acc(r, q)) = z))
    end
    unroll = Expr[]
    for u in 0:(U - 1)
        append!(unroll, body_expr(:(kk + $u), Symbol(:u, u)))
    end
    tail = body_expr(:kk, :t)
    zero_stores = Expr[]
    one_stores = Expr[]
    beta_stores = Expr[]
    for r in 0:(MR - 1), q in 0:(NV - 1)
        d = :(_padd(cp, $(r) * ldc + $(q * VW)))
        push!(zero_stores, :(_vstore!(Val($VW), $d, $(acc(r, q)))))
        push!(
            one_stores, :(_vstore!(Val($VW), $d, _vadd(_vload(Val($VW), $d), $(acc(r, q)))))
        )
        push!(
            beta_stores,
            :(_vstore!(
                Val($VW), $d, _vadd(_vscale(beta, _vload(Val($VW), $d)), $(acc(r, q)))
            )),
        )
    end
    stores = quote
        if iszero(beta)
            $(zero_stores...)
        elseif isone(beta)
            $(one_stores...)
        else
            $(beta_stores...)
        end
    end
    cond = final ? :(row0 < m) : :(row0 + $MR <= m)
    tile = Expr(
        :block,
        init...,
        :(kk = 0),
        quote
            while kk + $U <= k
                $(unroll...)
                kk += $U
            end
            while kk < k
                $(tail...)
                kk += 1
            end
        end,
        :(cp = _padd(c, row0 * ldc)),
        stores,
        :(row0 += $MR),
    )
    return quote
        while $cond
            $tile
        end
        nothing
    end
end

# AVX-512-width row-tail kernels: after the wide 12-row (f32) or 8-row (f64)
# loop, the remaining 1..11 / 1..7 rows must still run in multi-row register
# tiles instead of one row at a time (the single-row tail re-loads B for every
# row and is many times slower per element).
@generated function _direct_avx512_tail_f32!(
    ::Val{NCOL},
    ::Val{ATR},
    ::Val{AONE},
    c::Ptr{Float32},
    ldc::Int,
    a::Ptr{Float32},
    lda::Int,
    b::Ptr{Float32},
    ldb::Int,
    m::Int,
    k::Int,
    i0::Int,
    alpha::Float32,
    beta::Float32,
) where {NCOL,ATR,AONE}
    ex = Expr[]
    push!(ex, :(row = i0))
    for RB in (8, 4, 2, 1)
        sym(r, q) = Symbol(:c_, RB, :_, r, :_, q)
        body = Expr[]
        push!(body, :(z = _v16f32splat(0.0f0)))
        for r in 0:(RB - 1), q in 0:(NCOL - 1)
            push!(body, :($(sym(r, q)) = z))
        end
        push!(body, :(kk = 0))
        inner = Expr[]
        for q in 0:(NCOL - 1)
            push!(
                inner, :($(Symbol(:bq_, q)) = _v16f32load(_padd(b, kk * ldb + $(q * 16))))
            )
        end
        for r in 0:(RB - 1)
            av = Symbol(:av_, r)
            avv = Symbol(:avv_, r)
            push!(inner, :($av = _dgemm_a(Val(ATR), a, lda, row + $r, kk)))
            AONE || push!(inner, :($av *= alpha))
            push!(inner, :($avv = _v16f32splat($av)))
            for q in 0:(NCOL - 1)
                push!(
                    inner,
                    :($(sym(r, q)) = _v16f32fmadd($avv, $(Symbol(:bq_, q)), $(sym(r, q)))),
                )
            end
        end
        push!(inner, :(kk += 1))
        push!(body, Expr(:while, :(kk < k), Expr(:block, inner...)))
        stores = Expr[]
        for r in 0:(RB - 1)
            cp = Symbol(:cp_, r)
            push!(stores, :($cp = _padd(c, (row + $r) * ldc)))
            for q in 0:(NCOL - 1)
                push!(
                    stores,
                    :(_dgemm_store_zmm16!(_padd($cp, $(q * 16)), $(sym(r, q)), beta)),
                )
            end
        end
        append!(body, stores)
        push!(body, :(row += $RB))
        push!(ex, Expr(:while, :(row + $RB <= m), Expr(:block, body...)))
    end
    push!(ex, :(return nothing))
    return Expr(:block, ex...)
end

@generated function _direct_avx512_tail_f64!(
    ::Val{NCOL},
    ::Val{ATR},
    ::Val{AONE},
    c::Ptr{Float64},
    ldc::Int,
    a::Ptr{Float64},
    lda::Int,
    b::Ptr{Float64},
    ldb::Int,
    m::Int,
    k::Int,
    i0::Int,
    alpha::Float64,
    beta::Float64,
) where {NCOL,ATR,AONE}
    ex = Expr[]
    push!(ex, :(row = i0))
    for RB in (4, 2, 1)
        sym(r, q) = Symbol(:c_, RB, :_, r, :_, q)
        body = Expr[]
        push!(body, :(z = _v8f64splat(0.0)))
        for r in 0:(RB - 1), q in 0:(NCOL - 1)
            push!(body, :($(sym(r, q)) = z))
        end
        push!(body, :(kk = 0))
        inner = Expr[]
        for q in 0:(NCOL - 1)
            push!(inner, :($(Symbol(:bq_, q)) = _v8f64load(_padd(b, kk * ldb + $(q * 8)))))
        end
        for r in 0:(RB - 1)
            av = Symbol(:av_, r)
            avv = Symbol(:avv_, r)
            push!(inner, :($av = _dgemm_a(Val(ATR), a, lda, row + $r, kk)))
            AONE || push!(inner, :($av *= alpha))
            push!(inner, :($avv = _v8f64splat($av)))
            for q in 0:(NCOL - 1)
                push!(
                    inner,
                    :($(sym(r, q)) = _v8f64fmadd($avv, $(Symbol(:bq_, q)), $(sym(r, q)))),
                )
            end
        end
        push!(inner, :(kk += 1))
        push!(body, Expr(:while, :(kk < k), Expr(:block, inner...)))
        stores = Expr[]
        for r in 0:(RB - 1)
            cp = Symbol(:cp_, r)
            push!(stores, :($cp = _padd(c, (row + $r) * ldc)))
            for q in 0:(NCOL - 1)
                push!(
                    stores, :(_dgemm_store_zmm!(_padd($cp, $(q * 8)), $(sym(r, q)), beta))
                )
            end
        end
        append!(body, stores)
        push!(body, :(row += $RB))
        push!(ex, Expr(:while, :(row + $RB <= m), Expr(:block, body...)))
    end
    push!(ex, :(return nothing))
    return Expr(:block, ex...)
end

# Not inlined: `@inline` does not reach an `@generated` body (it would need
# `Expr(:meta, :inline)` in the generated code), and the kernels were tuned
# and benchmarked as out-of-line calls.
@generated function _direct_colblock!(
    ::Type{T},
    ::Val{NV},
    ::Val{ATR},
    ::Val{AONE},
    c::Ptr{T},
    ldc::Int,
    a::Ptr{T},
    lda::Int,
    b::Ptr{T},
    ldb::Int,
    m::Int,
    k::Int,
    alpha::T,
    beta::T,
) where {T,NV,ATR,AONE}
    mr = max(2, min((16 - NV - 1) ÷ NV, 16))
    stmts = Expr[]
    push!(stmts, :(row0 = 0))
    push!(stmts, _direct_row_loop_expr(T, mr, NV, ATR, AONE, :primary, mr == 1))
    if mr > 1
        for rb in (8, 4, 2)
            rb < mr || continue
            push!(
                stmts, _direct_row_loop_expr(T, rb, NV, ATR, AONE, Symbol(:tail, rb), false)
            )
        end
        push!(stmts, _direct_row_loop_expr(T, 1, NV, ATR, AONE, :final, true))
    end
    return Expr(:block, stmts..., :(return nothing))
end

# Short row counts use balanced 8/4-row tiles instead of a tall primary tile
# plus a narrow tail (e.g. the 14-row tile for NV=1 or 6-row f64 NV=2 tile).
@generated function _direct_colblock_small!(
    ::Type{T},
    ::Val{NV},
    ::Val{ATR},
    ::Val{AONE},
    c::Ptr{T},
    ldc::Int,
    a::Ptr{T},
    lda::Int,
    b::Ptr{T},
    ldb::Int,
    m::Int,
    k::Int,
    alpha::T,
    beta::T,
) where {T,NV,ATR,AONE}
    mr = NV == 1 ? 8 : 4
    stmts = Expr[]
    push!(stmts, :(row0 = 0))
    push!(stmts, _direct_row_loop_expr(T, mr, NV, ATR, AONE, :smallprimary, false))
    for rb in (4, 2)
        rb < mr || continue
        push!(stmts, _direct_row_loop_expr(T, rb, NV, ATR, AONE, Symbol(:small, rb), false))
    end
    push!(stmts, _direct_row_loop_expr(T, 1, NV, ATR, AONE, :smallfinal, true))
    return Expr(:block, stmts..., :(return nothing))
end

@inline function _dgemm_store_zmm!(cp::Ptr{Float64}, v::NTuple{8,Float64}, beta::Float64)
    if iszero(beta)
        _v8f64store!(cp, v)
    elseif isone(beta)
        _v8f64store!(cp, _v8f64add(_v8f64load(cp), v))
    else
        _v8f64store!(cp, _v8f64add(_v8f64mul(_v8f64splat(beta), _v8f64load(cp)), v))
    end
    return nothing
end
@inline function _dgemm_store_zmm16!(cp::Ptr{Float32}, v::NTuple{16,Float32}, beta::Float32)
    if iszero(beta)
        _v16f32store!(cp, v)
    elseif isone(beta)
        _v16f32store!(cp, _v16f32add(_v16f32load(cp), v))
    else
        _v16f32store!(cp, _v16f32add(_v16f32mul(_v16f32splat(beta), _v16f32load(cp)), v))
    end
    return nothing
end

@noinline function _direct_bn_float64_avx512_v3!(
    c::Ptr{Float64},
    ldc::Int,
    a::Ptr{Float64},
    lda::Int,
    b::Ptr{Float64},
    ldb::Int,
    m::Int,
    k::Int,
    alpha::Float64,
    beta::Float64,
    ::Val{ATR},
    ::Val{AONE},
) where {ATR,AONE}
    VW = 8
    i0 = 0
    while i0 + 8 <= m
        z = _v8f64splat(0.0)
        c0_0 = z
        c0_1 = z
        c0_2 = z
        c1_0 = z
        c1_1 = z
        c1_2 = z
        c2_0 = z
        c2_1 = z
        c2_2 = z
        c3_0 = z
        c3_1 = z
        c3_2 = z
        c4_0 = z
        c4_1 = z
        c4_2 = z
        c5_0 = z
        c5_1 = z
        c5_2 = z
        c6_0 = z
        c6_1 = z
        c6_2 = z
        c7_0 = z
        c7_1 = z
        c7_2 = z
        kk = 0
        while kk < k
            b0 = _v8f64load(_padd(b, kk * ldb + 0))
            b1 = _v8f64load(_padd(b, kk * ldb + 8))
            b2 = _v8f64load(_padd(b, kk * ldb + 16))
            a0 = _dgemm_a(Val(ATR), a, lda, i0 + 0, kk)
            if !AONE
                a0 *= alpha
            end
            av0 = _v8f64splat(a0)
            a1 = _dgemm_a(Val(ATR), a, lda, i0 + 1, kk)
            if !AONE
                a1 *= alpha
            end
            av1 = _v8f64splat(a1)
            a2 = _dgemm_a(Val(ATR), a, lda, i0 + 2, kk)
            if !AONE
                a2 *= alpha
            end
            av2 = _v8f64splat(a2)
            a3 = _dgemm_a(Val(ATR), a, lda, i0 + 3, kk)
            if !AONE
                a3 *= alpha
            end
            av3 = _v8f64splat(a3)
            a4 = _dgemm_a(Val(ATR), a, lda, i0 + 4, kk)
            if !AONE
                a4 *= alpha
            end
            av4 = _v8f64splat(a4)
            a5 = _dgemm_a(Val(ATR), a, lda, i0 + 5, kk)
            if !AONE
                a5 *= alpha
            end
            av5 = _v8f64splat(a5)
            a6 = _dgemm_a(Val(ATR), a, lda, i0 + 6, kk)
            if !AONE
                a6 *= alpha
            end
            av6 = _v8f64splat(a6)
            a7 = _dgemm_a(Val(ATR), a, lda, i0 + 7, kk)
            if !AONE
                a7 *= alpha
            end
            av7 = _v8f64splat(a7)
            c0_0 = _v8f64fmadd(av0, b0, c0_0)
            c0_1 = _v8f64fmadd(av0, b1, c0_1)
            c0_2 = _v8f64fmadd(av0, b2, c0_2)
            c1_0 = _v8f64fmadd(av1, b0, c1_0)
            c1_1 = _v8f64fmadd(av1, b1, c1_1)
            c1_2 = _v8f64fmadd(av1, b2, c1_2)
            c2_0 = _v8f64fmadd(av2, b0, c2_0)
            c2_1 = _v8f64fmadd(av2, b1, c2_1)
            c2_2 = _v8f64fmadd(av2, b2, c2_2)
            c3_0 = _v8f64fmadd(av3, b0, c3_0)
            c3_1 = _v8f64fmadd(av3, b1, c3_1)
            c3_2 = _v8f64fmadd(av3, b2, c3_2)
            c4_0 = _v8f64fmadd(av4, b0, c4_0)
            c4_1 = _v8f64fmadd(av4, b1, c4_1)
            c4_2 = _v8f64fmadd(av4, b2, c4_2)
            c5_0 = _v8f64fmadd(av5, b0, c5_0)
            c5_1 = _v8f64fmadd(av5, b1, c5_1)
            c5_2 = _v8f64fmadd(av5, b2, c5_2)
            c6_0 = _v8f64fmadd(av6, b0, c6_0)
            c6_1 = _v8f64fmadd(av6, b1, c6_1)
            c6_2 = _v8f64fmadd(av6, b2, c6_2)
            c7_0 = _v8f64fmadd(av7, b0, c7_0)
            c7_1 = _v8f64fmadd(av7, b1, c7_1)
            c7_2 = _v8f64fmadd(av7, b2, c7_2)
            kk += 1
        end
        cp = _padd(c, i0 * ldc)
        _dgemm_store_zmm!(_padd(cp, 0 * ldc + 0), c0_0, beta)
        _dgemm_store_zmm!(_padd(cp, 0 * ldc + 8), c0_1, beta)
        _dgemm_store_zmm!(_padd(cp, 0 * ldc + 16), c0_2, beta)
        _dgemm_store_zmm!(_padd(cp, 1 * ldc + 0), c1_0, beta)
        _dgemm_store_zmm!(_padd(cp, 1 * ldc + 8), c1_1, beta)
        _dgemm_store_zmm!(_padd(cp, 1 * ldc + 16), c1_2, beta)
        _dgemm_store_zmm!(_padd(cp, 2 * ldc + 0), c2_0, beta)
        _dgemm_store_zmm!(_padd(cp, 2 * ldc + 8), c2_1, beta)
        _dgemm_store_zmm!(_padd(cp, 2 * ldc + 16), c2_2, beta)
        _dgemm_store_zmm!(_padd(cp, 3 * ldc + 0), c3_0, beta)
        _dgemm_store_zmm!(_padd(cp, 3 * ldc + 8), c3_1, beta)
        _dgemm_store_zmm!(_padd(cp, 3 * ldc + 16), c3_2, beta)
        _dgemm_store_zmm!(_padd(cp, 4 * ldc + 0), c4_0, beta)
        _dgemm_store_zmm!(_padd(cp, 4 * ldc + 8), c4_1, beta)
        _dgemm_store_zmm!(_padd(cp, 4 * ldc + 16), c4_2, beta)
        _dgemm_store_zmm!(_padd(cp, 5 * ldc + 0), c5_0, beta)
        _dgemm_store_zmm!(_padd(cp, 5 * ldc + 8), c5_1, beta)
        _dgemm_store_zmm!(_padd(cp, 5 * ldc + 16), c5_2, beta)
        _dgemm_store_zmm!(_padd(cp, 6 * ldc + 0), c6_0, beta)
        _dgemm_store_zmm!(_padd(cp, 6 * ldc + 8), c6_1, beta)
        _dgemm_store_zmm!(_padd(cp, 6 * ldc + 16), c6_2, beta)
        _dgemm_store_zmm!(_padd(cp, 7 * ldc + 0), c7_0, beta)
        _dgemm_store_zmm!(_padd(cp, 7 * ldc + 8), c7_1, beta)
        _dgemm_store_zmm!(_padd(cp, 7 * ldc + 16), c7_2, beta)
        i0 += 8
    end
    _direct_avx512_tail_f64!(
        Val(3), Val(ATR), Val(AONE), c, ldc, a, lda, b, ldb, m, k, i0, alpha, beta
    )
    return nothing
end

@noinline function _direct_bn_float64_avx512_v2!(
    c::Ptr{Float64},
    ldc::Int,
    a::Ptr{Float64},
    lda::Int,
    b::Ptr{Float64},
    ldb::Int,
    m::Int,
    k::Int,
    alpha::Float64,
    beta::Float64,
    ::Val{ATR},
    ::Val{AONE},
) where {ATR,AONE}
    VW = 8
    i0 = 0
    while i0 + 8 <= m
        z = _v8f64splat(0.0)
        c0_0 = z
        c0_1 = z
        c1_0 = z
        c1_1 = z
        c2_0 = z
        c2_1 = z
        c3_0 = z
        c3_1 = z
        c4_0 = z
        c4_1 = z
        c5_0 = z
        c5_1 = z
        c6_0 = z
        c6_1 = z
        c7_0 = z
        c7_1 = z
        kk = 0
        while kk < k
            b0 = _v8f64load(_padd(b, kk * ldb + 0))
            b1 = _v8f64load(_padd(b, kk * ldb + 8))
            a0 = _dgemm_a(Val(ATR), a, lda, i0 + 0, kk)
            if !AONE
                a0 *= alpha
            end
            av0 = _v8f64splat(a0)
            a1 = _dgemm_a(Val(ATR), a, lda, i0 + 1, kk)
            if !AONE
                a1 *= alpha
            end
            av1 = _v8f64splat(a1)
            a2 = _dgemm_a(Val(ATR), a, lda, i0 + 2, kk)
            if !AONE
                a2 *= alpha
            end
            av2 = _v8f64splat(a2)
            a3 = _dgemm_a(Val(ATR), a, lda, i0 + 3, kk)
            if !AONE
                a3 *= alpha
            end
            av3 = _v8f64splat(a3)
            a4 = _dgemm_a(Val(ATR), a, lda, i0 + 4, kk)
            if !AONE
                a4 *= alpha
            end
            av4 = _v8f64splat(a4)
            a5 = _dgemm_a(Val(ATR), a, lda, i0 + 5, kk)
            if !AONE
                a5 *= alpha
            end
            av5 = _v8f64splat(a5)
            a6 = _dgemm_a(Val(ATR), a, lda, i0 + 6, kk)
            if !AONE
                a6 *= alpha
            end
            av6 = _v8f64splat(a6)
            a7 = _dgemm_a(Val(ATR), a, lda, i0 + 7, kk)
            if !AONE
                a7 *= alpha
            end
            av7 = _v8f64splat(a7)
            c0_0 = _v8f64fmadd(av0, b0, c0_0)
            c0_1 = _v8f64fmadd(av0, b1, c0_1)
            c1_0 = _v8f64fmadd(av1, b0, c1_0)
            c1_1 = _v8f64fmadd(av1, b1, c1_1)
            c2_0 = _v8f64fmadd(av2, b0, c2_0)
            c2_1 = _v8f64fmadd(av2, b1, c2_1)
            c3_0 = _v8f64fmadd(av3, b0, c3_0)
            c3_1 = _v8f64fmadd(av3, b1, c3_1)
            c4_0 = _v8f64fmadd(av4, b0, c4_0)
            c4_1 = _v8f64fmadd(av4, b1, c4_1)
            c5_0 = _v8f64fmadd(av5, b0, c5_0)
            c5_1 = _v8f64fmadd(av5, b1, c5_1)
            c6_0 = _v8f64fmadd(av6, b0, c6_0)
            c6_1 = _v8f64fmadd(av6, b1, c6_1)
            c7_0 = _v8f64fmadd(av7, b0, c7_0)
            c7_1 = _v8f64fmadd(av7, b1, c7_1)
            kk += 1
        end
        cp = _padd(c, i0 * ldc)
        _dgemm_store_zmm!(_padd(cp, 0 * ldc + 0), c0_0, beta)
        _dgemm_store_zmm!(_padd(cp, 0 * ldc + 8), c0_1, beta)
        _dgemm_store_zmm!(_padd(cp, 1 * ldc + 0), c1_0, beta)
        _dgemm_store_zmm!(_padd(cp, 1 * ldc + 8), c1_1, beta)
        _dgemm_store_zmm!(_padd(cp, 2 * ldc + 0), c2_0, beta)
        _dgemm_store_zmm!(_padd(cp, 2 * ldc + 8), c2_1, beta)
        _dgemm_store_zmm!(_padd(cp, 3 * ldc + 0), c3_0, beta)
        _dgemm_store_zmm!(_padd(cp, 3 * ldc + 8), c3_1, beta)
        _dgemm_store_zmm!(_padd(cp, 4 * ldc + 0), c4_0, beta)
        _dgemm_store_zmm!(_padd(cp, 4 * ldc + 8), c4_1, beta)
        _dgemm_store_zmm!(_padd(cp, 5 * ldc + 0), c5_0, beta)
        _dgemm_store_zmm!(_padd(cp, 5 * ldc + 8), c5_1, beta)
        _dgemm_store_zmm!(_padd(cp, 6 * ldc + 0), c6_0, beta)
        _dgemm_store_zmm!(_padd(cp, 6 * ldc + 8), c6_1, beta)
        _dgemm_store_zmm!(_padd(cp, 7 * ldc + 0), c7_0, beta)
        _dgemm_store_zmm!(_padd(cp, 7 * ldc + 8), c7_1, beta)
        i0 += 8
    end
    _direct_avx512_tail_f64!(
        Val(2), Val(ATR), Val(AONE), c, ldc, a, lda, b, ldb, m, k, i0, alpha, beta
    )
    return nothing
end

@noinline function _direct_bn_float64_avx512_v1!(
    c::Ptr{Float64},
    ldc::Int,
    a::Ptr{Float64},
    lda::Int,
    b::Ptr{Float64},
    ldb::Int,
    m::Int,
    k::Int,
    alpha::Float64,
    beta::Float64,
    ::Val{ATR},
    ::Val{AONE},
) where {ATR,AONE}
    VW = 8
    i0 = 0
    while i0 + 8 <= m
        z = _v8f64splat(0.0)
        c0_0 = z
        c1_0 = z
        c2_0 = z
        c3_0 = z
        c4_0 = z
        c5_0 = z
        c6_0 = z
        c7_0 = z
        kk = 0
        while kk < k
            b0 = _v8f64load(_padd(b, kk * ldb + 0))
            a0 = _dgemm_a(Val(ATR), a, lda, i0 + 0, kk)
            if !AONE
                a0 *= alpha
            end
            av0 = _v8f64splat(a0)
            a1 = _dgemm_a(Val(ATR), a, lda, i0 + 1, kk)
            if !AONE
                a1 *= alpha
            end
            av1 = _v8f64splat(a1)
            a2 = _dgemm_a(Val(ATR), a, lda, i0 + 2, kk)
            if !AONE
                a2 *= alpha
            end
            av2 = _v8f64splat(a2)
            a3 = _dgemm_a(Val(ATR), a, lda, i0 + 3, kk)
            if !AONE
                a3 *= alpha
            end
            av3 = _v8f64splat(a3)
            a4 = _dgemm_a(Val(ATR), a, lda, i0 + 4, kk)
            if !AONE
                a4 *= alpha
            end
            av4 = _v8f64splat(a4)
            a5 = _dgemm_a(Val(ATR), a, lda, i0 + 5, kk)
            if !AONE
                a5 *= alpha
            end
            av5 = _v8f64splat(a5)
            a6 = _dgemm_a(Val(ATR), a, lda, i0 + 6, kk)
            if !AONE
                a6 *= alpha
            end
            av6 = _v8f64splat(a6)
            a7 = _dgemm_a(Val(ATR), a, lda, i0 + 7, kk)
            if !AONE
                a7 *= alpha
            end
            av7 = _v8f64splat(a7)
            c0_0 = _v8f64fmadd(av0, b0, c0_0)
            c1_0 = _v8f64fmadd(av1, b0, c1_0)
            c2_0 = _v8f64fmadd(av2, b0, c2_0)
            c3_0 = _v8f64fmadd(av3, b0, c3_0)
            c4_0 = _v8f64fmadd(av4, b0, c4_0)
            c5_0 = _v8f64fmadd(av5, b0, c5_0)
            c6_0 = _v8f64fmadd(av6, b0, c6_0)
            c7_0 = _v8f64fmadd(av7, b0, c7_0)
            kk += 1
        end
        cp = _padd(c, i0 * ldc)
        _dgemm_store_zmm!(_padd(cp, 0 * ldc + 0), c0_0, beta)
        _dgemm_store_zmm!(_padd(cp, 1 * ldc + 0), c1_0, beta)
        _dgemm_store_zmm!(_padd(cp, 2 * ldc + 0), c2_0, beta)
        _dgemm_store_zmm!(_padd(cp, 3 * ldc + 0), c3_0, beta)
        _dgemm_store_zmm!(_padd(cp, 4 * ldc + 0), c4_0, beta)
        _dgemm_store_zmm!(_padd(cp, 5 * ldc + 0), c5_0, beta)
        _dgemm_store_zmm!(_padd(cp, 6 * ldc + 0), c6_0, beta)
        _dgemm_store_zmm!(_padd(cp, 7 * ldc + 0), c7_0, beta)
        i0 += 8
    end
    _direct_avx512_tail_f64!(
        Val(1), Val(ATR), Val(AONE), c, ldc, a, lda, b, ldb, m, k, i0, alpha, beta
    )
    return nothing
end

@noinline function _direct_bn_float32_avx512_v2!(
    c::Ptr{Float32},
    ldc::Int,
    a::Ptr{Float32},
    lda::Int,
    b::Ptr{Float32},
    ldb::Int,
    m::Int,
    k::Int,
    alpha::Float32,
    beta::Float32,
    ::Val{ATR},
    ::Val{AONE},
) where {ATR,AONE}
    VW = 16
    i0 = 0
    while i0 + 12 <= m
        z = _v16f32splat(0.0f0)
        c0_0 = z
        c0_1 = z
        c1_0 = z
        c1_1 = z
        c2_0 = z
        c2_1 = z
        c3_0 = z
        c3_1 = z
        c4_0 = z
        c4_1 = z
        c5_0 = z
        c5_1 = z
        c6_0 = z
        c6_1 = z
        c7_0 = z
        c7_1 = z
        c8_0 = z
        c8_1 = z
        c9_0 = z
        c9_1 = z
        c10_0 = z
        c10_1 = z
        c11_0 = z
        c11_1 = z
        kk = 0
        while kk < k
            b0 = _v16f32load(_padd(b, kk * ldb + 0))
            b1 = _v16f32load(_padd(b, kk * ldb + 16))
            a0 = _dgemm_a(Val(ATR), a, lda, i0 + 0, kk)
            if !AONE
                a0 *= alpha
            end
            av0 = _v16f32splat(a0)
            a1 = _dgemm_a(Val(ATR), a, lda, i0 + 1, kk)
            if !AONE
                a1 *= alpha
            end
            av1 = _v16f32splat(a1)
            a2 = _dgemm_a(Val(ATR), a, lda, i0 + 2, kk)
            if !AONE
                a2 *= alpha
            end
            av2 = _v16f32splat(a2)
            a3 = _dgemm_a(Val(ATR), a, lda, i0 + 3, kk)
            if !AONE
                a3 *= alpha
            end
            av3 = _v16f32splat(a3)
            a4 = _dgemm_a(Val(ATR), a, lda, i0 + 4, kk)
            if !AONE
                a4 *= alpha
            end
            av4 = _v16f32splat(a4)
            a5 = _dgemm_a(Val(ATR), a, lda, i0 + 5, kk)
            if !AONE
                a5 *= alpha
            end
            av5 = _v16f32splat(a5)
            a6 = _dgemm_a(Val(ATR), a, lda, i0 + 6, kk)
            if !AONE
                a6 *= alpha
            end
            av6 = _v16f32splat(a6)
            a7 = _dgemm_a(Val(ATR), a, lda, i0 + 7, kk)
            if !AONE
                a7 *= alpha
            end
            av7 = _v16f32splat(a7)
            a8 = _dgemm_a(Val(ATR), a, lda, i0 + 8, kk)
            if !AONE
                a8 *= alpha
            end
            av8 = _v16f32splat(a8)
            a9 = _dgemm_a(Val(ATR), a, lda, i0 + 9, kk)
            if !AONE
                a9 *= alpha
            end
            av9 = _v16f32splat(a9)
            a10 = _dgemm_a(Val(ATR), a, lda, i0 + 10, kk)
            if !AONE
                a10 *= alpha
            end
            av10 = _v16f32splat(a10)
            a11 = _dgemm_a(Val(ATR), a, lda, i0 + 11, kk)
            if !AONE
                a11 *= alpha
            end
            av11 = _v16f32splat(a11)
            c0_0 = _v16f32fmadd(av0, b0, c0_0)
            c0_1 = _v16f32fmadd(av0, b1, c0_1)
            c1_0 = _v16f32fmadd(av1, b0, c1_0)
            c1_1 = _v16f32fmadd(av1, b1, c1_1)
            c2_0 = _v16f32fmadd(av2, b0, c2_0)
            c2_1 = _v16f32fmadd(av2, b1, c2_1)
            c3_0 = _v16f32fmadd(av3, b0, c3_0)
            c3_1 = _v16f32fmadd(av3, b1, c3_1)
            c4_0 = _v16f32fmadd(av4, b0, c4_0)
            c4_1 = _v16f32fmadd(av4, b1, c4_1)
            c5_0 = _v16f32fmadd(av5, b0, c5_0)
            c5_1 = _v16f32fmadd(av5, b1, c5_1)
            c6_0 = _v16f32fmadd(av6, b0, c6_0)
            c6_1 = _v16f32fmadd(av6, b1, c6_1)
            c7_0 = _v16f32fmadd(av7, b0, c7_0)
            c7_1 = _v16f32fmadd(av7, b1, c7_1)
            c8_0 = _v16f32fmadd(av8, b0, c8_0)
            c8_1 = _v16f32fmadd(av8, b1, c8_1)
            c9_0 = _v16f32fmadd(av9, b0, c9_0)
            c9_1 = _v16f32fmadd(av9, b1, c9_1)
            c10_0 = _v16f32fmadd(av10, b0, c10_0)
            c10_1 = _v16f32fmadd(av10, b1, c10_1)
            c11_0 = _v16f32fmadd(av11, b0, c11_0)
            c11_1 = _v16f32fmadd(av11, b1, c11_1)
            kk += 1
        end
        cp = _padd(c, i0 * ldc)
        _dgemm_store_zmm16!(_padd(cp, 0 * ldc + 0), c0_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 0 * ldc + 16), c0_1, beta)
        _dgemm_store_zmm16!(_padd(cp, 1 * ldc + 0), c1_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 1 * ldc + 16), c1_1, beta)
        _dgemm_store_zmm16!(_padd(cp, 2 * ldc + 0), c2_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 2 * ldc + 16), c2_1, beta)
        _dgemm_store_zmm16!(_padd(cp, 3 * ldc + 0), c3_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 3 * ldc + 16), c3_1, beta)
        _dgemm_store_zmm16!(_padd(cp, 4 * ldc + 0), c4_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 4 * ldc + 16), c4_1, beta)
        _dgemm_store_zmm16!(_padd(cp, 5 * ldc + 0), c5_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 5 * ldc + 16), c5_1, beta)
        _dgemm_store_zmm16!(_padd(cp, 6 * ldc + 0), c6_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 6 * ldc + 16), c6_1, beta)
        _dgemm_store_zmm16!(_padd(cp, 7 * ldc + 0), c7_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 7 * ldc + 16), c7_1, beta)
        _dgemm_store_zmm16!(_padd(cp, 8 * ldc + 0), c8_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 8 * ldc + 16), c8_1, beta)
        _dgemm_store_zmm16!(_padd(cp, 9 * ldc + 0), c9_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 9 * ldc + 16), c9_1, beta)
        _dgemm_store_zmm16!(_padd(cp, 10 * ldc + 0), c10_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 10 * ldc + 16), c10_1, beta)
        _dgemm_store_zmm16!(_padd(cp, 11 * ldc + 0), c11_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 11 * ldc + 16), c11_1, beta)
        i0 += 12
    end
    _direct_avx512_tail_f32!(
        Val(2), Val(ATR), Val(AONE), c, ldc, a, lda, b, ldb, m, k, i0, alpha, beta
    )
    return nothing
end

@noinline function _direct_bn_float32_avx512_v1!(
    c::Ptr{Float32},
    ldc::Int,
    a::Ptr{Float32},
    lda::Int,
    b::Ptr{Float32},
    ldb::Int,
    m::Int,
    k::Int,
    alpha::Float32,
    beta::Float32,
    ::Val{ATR},
    ::Val{AONE},
) where {ATR,AONE}
    VW = 16
    i0 = 0
    while i0 + 12 <= m
        z = _v16f32splat(0.0f0)
        c0_0 = z
        c1_0 = z
        c2_0 = z
        c3_0 = z
        c4_0 = z
        c5_0 = z
        c6_0 = z
        c7_0 = z
        c8_0 = z
        c9_0 = z
        c10_0 = z
        c11_0 = z
        kk = 0
        while kk < k
            b0 = _v16f32load(_padd(b, kk * ldb + 0))
            a0 = _dgemm_a(Val(ATR), a, lda, i0 + 0, kk)
            if !AONE
                a0 *= alpha
            end
            av0 = _v16f32splat(a0)
            a1 = _dgemm_a(Val(ATR), a, lda, i0 + 1, kk)
            if !AONE
                a1 *= alpha
            end
            av1 = _v16f32splat(a1)
            a2 = _dgemm_a(Val(ATR), a, lda, i0 + 2, kk)
            if !AONE
                a2 *= alpha
            end
            av2 = _v16f32splat(a2)
            a3 = _dgemm_a(Val(ATR), a, lda, i0 + 3, kk)
            if !AONE
                a3 *= alpha
            end
            av3 = _v16f32splat(a3)
            a4 = _dgemm_a(Val(ATR), a, lda, i0 + 4, kk)
            if !AONE
                a4 *= alpha
            end
            av4 = _v16f32splat(a4)
            a5 = _dgemm_a(Val(ATR), a, lda, i0 + 5, kk)
            if !AONE
                a5 *= alpha
            end
            av5 = _v16f32splat(a5)
            a6 = _dgemm_a(Val(ATR), a, lda, i0 + 6, kk)
            if !AONE
                a6 *= alpha
            end
            av6 = _v16f32splat(a6)
            a7 = _dgemm_a(Val(ATR), a, lda, i0 + 7, kk)
            if !AONE
                a7 *= alpha
            end
            av7 = _v16f32splat(a7)
            a8 = _dgemm_a(Val(ATR), a, lda, i0 + 8, kk)
            if !AONE
                a8 *= alpha
            end
            av8 = _v16f32splat(a8)
            a9 = _dgemm_a(Val(ATR), a, lda, i0 + 9, kk)
            if !AONE
                a9 *= alpha
            end
            av9 = _v16f32splat(a9)
            a10 = _dgemm_a(Val(ATR), a, lda, i0 + 10, kk)
            if !AONE
                a10 *= alpha
            end
            av10 = _v16f32splat(a10)
            a11 = _dgemm_a(Val(ATR), a, lda, i0 + 11, kk)
            if !AONE
                a11 *= alpha
            end
            av11 = _v16f32splat(a11)
            c0_0 = _v16f32fmadd(av0, b0, c0_0)
            c1_0 = _v16f32fmadd(av1, b0, c1_0)
            c2_0 = _v16f32fmadd(av2, b0, c2_0)
            c3_0 = _v16f32fmadd(av3, b0, c3_0)
            c4_0 = _v16f32fmadd(av4, b0, c4_0)
            c5_0 = _v16f32fmadd(av5, b0, c5_0)
            c6_0 = _v16f32fmadd(av6, b0, c6_0)
            c7_0 = _v16f32fmadd(av7, b0, c7_0)
            c8_0 = _v16f32fmadd(av8, b0, c8_0)
            c9_0 = _v16f32fmadd(av9, b0, c9_0)
            c10_0 = _v16f32fmadd(av10, b0, c10_0)
            c11_0 = _v16f32fmadd(av11, b0, c11_0)
            kk += 1
        end
        cp = _padd(c, i0 * ldc)
        _dgemm_store_zmm16!(_padd(cp, 0 * ldc + 0), c0_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 1 * ldc + 0), c1_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 2 * ldc + 0), c2_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 3 * ldc + 0), c3_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 4 * ldc + 0), c4_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 5 * ldc + 0), c5_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 6 * ldc + 0), c6_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 7 * ldc + 0), c7_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 8 * ldc + 0), c8_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 9 * ldc + 0), c9_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 10 * ldc + 0), c10_0, beta)
        _dgemm_store_zmm16!(_padd(cp, 11 * ldc + 0), c11_0, beta)
        i0 += 12
    end
    _direct_avx512_tail_f32!(
        Val(1), Val(ATR), Val(AONE), c, ldc, a, lda, b, ldb, m, k, i0, alpha, beta
    )
    return nothing
end

@noinline function _direct_bn_f64_avx512!(
    c::Ptr{Float64},
    ldc::Int,
    a::Ptr{Float64},
    lda::Int,
    b::Ptr{Float64},
    ldb::Int,
    m::Int,
    n::Int,
    k::Int,
    alpha::Float64,
    beta::Float64,
    ::Val{ATR},
    ::Val{AONE},
) where {ATR,AONE}
    j0 = 0
    while j0 < n
        rem = n - j0
        cp = _padd(c, j0)
        bp = _padd(b, j0)
        if rem >= 24
            _direct_bn_float64_avx512_v3!(
                cp, ldc, a, lda, bp, ldb, m, k, alpha, beta, Val(ATR), Val(AONE)
            )
            j0 += 24
        elseif rem >= 16
            _direct_bn_float64_avx512_v2!(
                cp, ldc, a, lda, bp, ldb, m, k, alpha, beta, Val(ATR), Val(AONE)
            )
            j0 += 16
        elseif rem >= 8
            _direct_bn_float64_avx512_v1!(
                cp, ldc, a, lda, bp, ldb, m, k, alpha, beta, Val(ATR), Val(AONE)
            )
            j0 += 8
        elseif rem >= 4
            # 4-wide vector tile (the 12-wide packed-B/direct-A panels leave
            # 4 columns); same k-ordered FMA as the scalar tail, so results
            # are unchanged.
            if m <= 8
                _direct_colblock_small!(
                    Float64,
                    Val(1),
                    Val(ATR),
                    Val(AONE),
                    cp,
                    ldc,
                    a,
                    lda,
                    bp,
                    ldb,
                    m,
                    k,
                    alpha,
                    beta,
                )
            else
                _direct_colblock!(
                    Float64,
                    Val(1),
                    Val(ATR),
                    Val(AONE),
                    cp,
                    ldc,
                    a,
                    lda,
                    bp,
                    ldb,
                    m,
                    k,
                    alpha,
                    beta,
                )
            end
            j0 += 4
        else
            _direct_bn_f64_scalar!(
                cp, ldc, a, lda, bp, ldb, m, k, rem, alpha, beta, Val(ATR), Val(AONE)
            )
            j0 = n
        end
    end
    return nothing
end

@noinline function _direct_bn_f32_avx512!(
    c::Ptr{Float32},
    ldc::Int,
    a::Ptr{Float32},
    lda::Int,
    b::Ptr{Float32},
    ldb::Int,
    m::Int,
    n::Int,
    k::Int,
    alpha::Float32,
    beta::Float32,
    ::Val{ATR},
    ::Val{AONE},
) where {ATR,AONE}
    j0 = 0
    while j0 < n
        rem = n - j0
        cp = _padd(c, j0)
        bp = _padd(b, j0)
        if rem >= 32
            _direct_bn_float32_avx512_v2!(
                cp, ldc, a, lda, bp, ldb, m, k, alpha, beta, Val(ATR), Val(AONE)
            )
            j0 += 32
        elseif rem >= 16
            _direct_bn_float32_avx512_v1!(
                cp, ldc, a, lda, bp, ldb, m, k, alpha, beta, Val(ATR), Val(AONE)
            )
            j0 += 16
        elseif rem >= 8
            # 8-wide (AVX2-width) fallback for the leftover columns: the
            # AVX-512 direct tiles cover 16/32 columns, so without this an
            # 8-column tail (e.g. QR panels on n = 1024 - k*24) would fall
            # into the scalar kernel and dominate the whole product.
            if m <= 8
                _direct_colblock_small!(
                    Float32,
                    Val(1),
                    Val(ATR),
                    Val(AONE),
                    cp,
                    ldc,
                    a,
                    lda,
                    bp,
                    ldb,
                    m,
                    k,
                    alpha,
                    beta,
                )
            else
                _direct_colblock!(
                    Float32,
                    Val(1),
                    Val(ATR),
                    Val(AONE),
                    cp,
                    ldc,
                    a,
                    lda,
                    bp,
                    ldb,
                    m,
                    k,
                    alpha,
                    beta,
                )
            end
            j0 += 8
        else
            _direct_bn_f32_scalar!(
                cp, ldc, a, lda, bp, ldb, m, k, rem, alpha, beta, Val(ATR), Val(AONE)
            )
            j0 = n
        end
    end
    return nothing
end

# Inlined on purpose (with `_direct_bn_f32!`): on AVX2 hosts this measured
# 3-6% (f64) and 15-20% (f32) faster than @noinline for 4^3..200^3 GEMMs, at
# the cost of extra compile time on first use.
@inline function _direct_bn_f64!(
    c::Ptr{Float64},
    ldc::Int,
    a::Ptr{Float64},
    lda::Int,
    b::Ptr{Float64},
    ldb::Int,
    m::Int,
    n::Int,
    k::Int,
    alpha::Float64,
    beta::Float64,
    ::Val{ATR},
    ::Val{AONE},
) where {ATR,AONE}
    j0 = 0
    while j0 < n
        rem = n - j0
        cp = _padd(c, j0)
        bp = _padd(b, j0)
        if rem >= 12 && rem != 16
            _direct_colblock!(
                Float64,
                Val(3),
                Val(ATR),
                Val(AONE),
                cp,
                ldc,
                a,
                lda,
                bp,
                ldb,
                m,
                k,
                alpha,
                beta,
            )
            j0 += 12
        elseif rem >= 8
            if m <= 8
                _direct_colblock_small!(
                    Float64,
                    Val(2),
                    Val(ATR),
                    Val(AONE),
                    cp,
                    ldc,
                    a,
                    lda,
                    bp,
                    ldb,
                    m,
                    k,
                    alpha,
                    beta,
                )
            else
                _direct_colblock!(
                    Float64,
                    Val(2),
                    Val(ATR),
                    Val(AONE),
                    cp,
                    ldc,
                    a,
                    lda,
                    bp,
                    ldb,
                    m,
                    k,
                    alpha,
                    beta,
                )
            end
            j0 += 8
        elseif rem >= 4
            if m <= 8
                _direct_colblock_small!(
                    Float64,
                    Val(1),
                    Val(ATR),
                    Val(AONE),
                    cp,
                    ldc,
                    a,
                    lda,
                    bp,
                    ldb,
                    m,
                    k,
                    alpha,
                    beta,
                )
            else
                _direct_colblock!(
                    Float64,
                    Val(1),
                    Val(ATR),
                    Val(AONE),
                    cp,
                    ldc,
                    a,
                    lda,
                    bp,
                    ldb,
                    m,
                    k,
                    alpha,
                    beta,
                )
            end
            j0 += 4
        else
            _direct_bn_f64_scalar!(
                cp, ldc, a, lda, bp, ldb, m, k, rem, alpha, beta, Val(ATR), Val(AONE)
            )
            j0 = n
        end
    end
    return nothing
end

@inline function _direct_bn_f32!(
    c::Ptr{Float32},
    ldc::Int,
    a::Ptr{Float32},
    lda::Int,
    b::Ptr{Float32},
    ldb::Int,
    m::Int,
    n::Int,
    k::Int,
    alpha::Float32,
    beta::Float32,
    ::Val{ATR},
    ::Val{AONE},
) where {ATR,AONE}
    j0 = 0
    while j0 < n
        rem = n - j0
        cp = _padd(c, j0)
        bp = _padd(b, j0)
        if rem >= 16
            if m <= 8
                _direct_colblock_small!(
                    Float32,
                    Val(2),
                    Val(ATR),
                    Val(AONE),
                    cp,
                    ldc,
                    a,
                    lda,
                    bp,
                    ldb,
                    m,
                    k,
                    alpha,
                    beta,
                )
            else
                _direct_colblock!(
                    Float32,
                    Val(2),
                    Val(ATR),
                    Val(AONE),
                    cp,
                    ldc,
                    a,
                    lda,
                    bp,
                    ldb,
                    m,
                    k,
                    alpha,
                    beta,
                )
            end
            j0 += 16
        elseif rem >= 8
            if m <= 8
                _direct_colblock_small!(
                    Float32,
                    Val(1),
                    Val(ATR),
                    Val(AONE),
                    cp,
                    ldc,
                    a,
                    lda,
                    bp,
                    ldb,
                    m,
                    k,
                    alpha,
                    beta,
                )
            else
                _direct_colblock!(
                    Float32,
                    Val(1),
                    Val(ATR),
                    Val(AONE),
                    cp,
                    ldc,
                    a,
                    lda,
                    bp,
                    ldb,
                    m,
                    k,
                    alpha,
                    beta,
                )
            end
            j0 += 8
        else
            _direct_bn_f32_scalar!(
                cp, ldc, a, lda, bp, ldb, m, k, rem, alpha, beta, Val(ATR), Val(AONE)
            )
            j0 = n
        end
    end
    return nothing
end

# Same (src, source stride in bytes, dst, destination stride in bytes) order
# as `_transpose8x8_f32!` / `_transpose4x4_f64!`.
@inline function _transpose8x8_f64!(
    src::Ptr{Float64}, lds::Int, dst::Ptr{Float64}, ldd::Int
)
    t = _transpose4x4_f64!
    sl = lds ÷ 8
    dl = ldd ÷ 8
    t(src, lds, dst, ldd)
    t(_padd(src, 4 * sl), lds, _padd(dst, 4), ldd)
    t(_padd(src, 4), lds, _padd(dst, 4 * dl), ldd)
    t(_padd(src, 4 * sl + 4), lds, _padd(dst, 4 * dl + 4), ldd)
    return nothing
end

@noinline function _transpose_panel!(
    ::Type{T}, tmp::Ptr{T}, b::Ptr{T}, ldb::Int, w::Int, k::Int
) where {T}
    if T === Float64
        p0 = 0
        while p0 + 8 <= k
            j0 = 0
            while j0 + 8 <= w
                _transpose8x8_f64!(
                    _padd(b, j0 * ldb + p0), ldb * 8, _padd(tmp, p0 * w + j0), w * 8
                )
                j0 += 8
            end
            while j0 + 4 <= w
                _transpose4x4_f64!(
                    _padd(b, j0 * ldb + p0), ldb * 8, _padd(tmp, p0 * w + j0), w * 8
                )
                _transpose4x4_f64!(
                    _padd(b, j0 * ldb + p0 + 4),
                    ldb * 8,
                    _padd(tmp, (p0 + 4) * w + j0),
                    w * 8,
                )
                j0 += 4
            end
            while j0 < w
                r = 0
                while r < 8
                    unsafe_store!(
                        _padd(tmp, (p0 + r) * w + j0),
                        unsafe_load(_padd(b, j0 * ldb + p0 + r)),
                    )
                    r += 1
                end
                j0 += 1
            end
            p0 += 8
        end
        while p0 + 4 <= k
            j0 = 0
            while j0 + 4 <= w
                _transpose4x4_f64!(
                    _padd(b, j0 * ldb + p0), ldb * 8, _padd(tmp, p0 * w + j0), w * 8
                )
                j0 += 4
            end
            while j0 < w
                r = 0
                while r < 4
                    unsafe_store!(
                        _padd(tmp, (p0 + r) * w + j0),
                        unsafe_load(_padd(b, j0 * ldb + p0 + r)),
                    )
                    r += 1
                end
                j0 += 1
            end
            p0 += 4
        end
        while p0 < k
            j = 0
            while j < w
                unsafe_store!(_padd(tmp, p0 * w + j), unsafe_load(_padd(b, j * ldb + p0)))
                j += 1
            end
            p0 += 1
        end
    else
        p0 = 0
        while p0 + 8 <= k
            j0 = 0
            while j0 + 8 <= w
                _transpose8x8_f32!(
                    _padd(b, j0 * ldb + p0), ldb * 4, _padd(tmp, p0 * w + j0), w * 4
                )
                j0 += 8
            end
            while j0 < w
                r = 0
                while r < 8
                    unsafe_store!(
                        _padd(tmp, (p0 + r) * w + j0),
                        unsafe_load(_padd(b, j0 * ldb + p0 + r)),
                    )
                    r += 1
                end
                j0 += 1
            end
            p0 += 8
        end
        while p0 < k
            j = 0
            while j < w
                unsafe_store!(_padd(tmp, p0 * w + j), unsafe_load(_padd(b, j * ldb + p0)))
                j += 1
            end
            p0 += 1
        end
    end
    return nothing
end

@inline function _tiny8_store_f32!(
    ::Val{HASBETA}, c::Ptr{Float32}, ldc::Int, beta::Float32, c0, c1, c2, c3, c4, c5, c6, c7
) where {HASBETA}
    if !HASBETA || iszero(beta)
        _vstore!(Val(8), _padd(c, 0 * ldc), c0)
        _vstore!(Val(8), _padd(c, 1 * ldc), c1)
        _vstore!(Val(8), _padd(c, 2 * ldc), c2)
        _vstore!(Val(8), _padd(c, 3 * ldc), c3)
        _vstore!(Val(8), _padd(c, 4 * ldc), c4)
        _vstore!(Val(8), _padd(c, 5 * ldc), c5)
        _vstore!(Val(8), _padd(c, 6 * ldc), c6)
        _vstore!(Val(8), _padd(c, 7 * ldc), c7)
    elseif isone(beta)
        _vstore!(Val(8), _padd(c, 0 * ldc), _vadd(_vload(Val(8), _padd(c, 0 * ldc)), c0))
        _vstore!(Val(8), _padd(c, 1 * ldc), _vadd(_vload(Val(8), _padd(c, 1 * ldc)), c1))
        _vstore!(Val(8), _padd(c, 2 * ldc), _vadd(_vload(Val(8), _padd(c, 2 * ldc)), c2))
        _vstore!(Val(8), _padd(c, 3 * ldc), _vadd(_vload(Val(8), _padd(c, 3 * ldc)), c3))
        _vstore!(Val(8), _padd(c, 4 * ldc), _vadd(_vload(Val(8), _padd(c, 4 * ldc)), c4))
        _vstore!(Val(8), _padd(c, 5 * ldc), _vadd(_vload(Val(8), _padd(c, 5 * ldc)), c5))
        _vstore!(Val(8), _padd(c, 6 * ldc), _vadd(_vload(Val(8), _padd(c, 6 * ldc)), c6))
        _vstore!(Val(8), _padd(c, 7 * ldc), _vadd(_vload(Val(8), _padd(c, 7 * ldc)), c7))
    else
        for r in 0:7
            d = _padd(c, r * ldc)
            v = if r == 0
                c0
            elseif r == 1
                c1
            elseif r == 2
                c2
            elseif r == 3
                c3
            elseif r == 4
                c4
            elseif r == 5
                c5
            elseif r == 6
                c6
            else
                c7
            end
            _vstore!(Val(8), d, _vadd(_vscale(beta, _vload(Val(8), d)), v))
        end
    end
    return nothing
end

@inline function _tiny8_nn_f32!(
    c::Ptr{Float32},
    ldc::Int,
    a::Ptr{Float32},
    lda::Int,
    b::Ptr{Float32},
    ldb::Int,
    alpha::Float32,
    beta::Float32,
)
    z = _vzero(Val(8), Float32)
    c0 = z
    c1 = z
    c2 = z
    c3 = z
    c4 = z
    c5 = z
    c6 = z
    c7 = z
    if alpha == 1.0f0
        @inbounds for kk in 0:7
            bv = _vload(Val(8), _padd(b, kk * ldb))
            c0 = _vmuladd(unsafe_load(_padd(a, 0 * lda + kk)), bv, c0)
            c1 = _vmuladd(unsafe_load(_padd(a, 1 * lda + kk)), bv, c1)
            c2 = _vmuladd(unsafe_load(_padd(a, 2 * lda + kk)), bv, c2)
            c3 = _vmuladd(unsafe_load(_padd(a, 3 * lda + kk)), bv, c3)
            c4 = _vmuladd(unsafe_load(_padd(a, 4 * lda + kk)), bv, c4)
            c5 = _vmuladd(unsafe_load(_padd(a, 5 * lda + kk)), bv, c5)
            c6 = _vmuladd(unsafe_load(_padd(a, 6 * lda + kk)), bv, c6)
            c7 = _vmuladd(unsafe_load(_padd(a, 7 * lda + kk)), bv, c7)
        end
    else
        @inbounds for kk in 0:7
            bv = _vload(Val(8), _padd(b, kk * ldb))
            c0 = _vmuladd(alpha * unsafe_load(_padd(a, 0 * lda + kk)), bv, c0)
            c1 = _vmuladd(alpha * unsafe_load(_padd(a, 1 * lda + kk)), bv, c1)
            c2 = _vmuladd(alpha * unsafe_load(_padd(a, 2 * lda + kk)), bv, c2)
            c3 = _vmuladd(alpha * unsafe_load(_padd(a, 3 * lda + kk)), bv, c3)
            c4 = _vmuladd(alpha * unsafe_load(_padd(a, 4 * lda + kk)), bv, c4)
            c5 = _vmuladd(alpha * unsafe_load(_padd(a, 5 * lda + kk)), bv, c5)
            c6 = _vmuladd(alpha * unsafe_load(_padd(a, 6 * lda + kk)), bv, c6)
            c7 = _vmuladd(alpha * unsafe_load(_padd(a, 7 * lda + kk)), bv, c7)
        end
    end
    _tiny8_store_f32!(Val(true), c, ldc, beta, c0, c1, c2, c3, c4, c5, c6, c7)
    return nothing
end

@inline function _tiny8_nn_f64_block!(
    c::Ptr{Float64},
    ldc::Int,
    a::Ptr{Float64},
    lda::Int,
    b::Ptr{Float64},
    ldb::Int,
    alpha::Float64,
    beta::Float64,
    row0::Int,
)
    z = _vzero(Val(4), Float64)
    c00 = z
    c01 = z
    c10 = z
    c11 = z
    c20 = z
    c21 = z
    c30 = z
    c31 = z
    if alpha == 1.0
        @inbounds for kk in 0:7
            b0 = _vload(Val(4), _padd(b, kk * ldb))
            b1 = _vload(Val(4), _padd(b, kk * ldb + 4))
            a0 = unsafe_load(_padd(a, row0 * lda + kk))
            a1 = unsafe_load(_padd(a, (row0 + 1) * lda + kk))
            a2 = unsafe_load(_padd(a, (row0 + 2) * lda + kk))
            a3 = unsafe_load(_padd(a, (row0 + 3) * lda + kk))
            c00 = _vmuladd(a0, b0, c00)
            c01 = _vmuladd(a0, b1, c01)
            c10 = _vmuladd(a1, b0, c10)
            c11 = _vmuladd(a1, b1, c11)
            c20 = _vmuladd(a2, b0, c20)
            c21 = _vmuladd(a2, b1, c21)
            c30 = _vmuladd(a3, b0, c30)
            c31 = _vmuladd(a3, b1, c31)
        end
    else
        @inbounds for kk in 0:7
            b0 = _vload(Val(4), _padd(b, kk * ldb))
            b1 = _vload(Val(4), _padd(b, kk * ldb + 4))
            a0 = alpha * unsafe_load(_padd(a, row0 * lda + kk))
            a1 = alpha * unsafe_load(_padd(a, (row0 + 1) * lda + kk))
            a2 = alpha * unsafe_load(_padd(a, (row0 + 2) * lda + kk))
            a3 = alpha * unsafe_load(_padd(a, (row0 + 3) * lda + kk))
            c00 = _vmuladd(a0, b0, c00)
            c01 = _vmuladd(a0, b1, c01)
            c10 = _vmuladd(a1, b0, c10)
            c11 = _vmuladd(a1, b1, c11)
            c20 = _vmuladd(a2, b0, c20)
            c21 = _vmuladd(a2, b1, c21)
            c30 = _vmuladd(a3, b0, c30)
            c31 = _vmuladd(a3, b1, c31)
        end
    end
    cp = _padd(c, row0 * ldc)
    if iszero(beta)
        _vstore!(Val(4), _padd(cp, 0 * ldc), c00)
        _vstore!(Val(4), _padd(cp, 0 * ldc + 4), c01)
        _vstore!(Val(4), _padd(cp, 1 * ldc), c10)
        _vstore!(Val(4), _padd(cp, 1 * ldc + 4), c11)
        _vstore!(Val(4), _padd(cp, 2 * ldc), c20)
        _vstore!(Val(4), _padd(cp, 2 * ldc + 4), c21)
        _vstore!(Val(4), _padd(cp, 3 * ldc), c30)
        _vstore!(Val(4), _padd(cp, 3 * ldc + 4), c31)
    elseif isone(beta)
        _vstore!(Val(4), _padd(cp, 0 * ldc), _vadd(_vload(Val(4), _padd(cp, 0 * ldc)), c00))
        _vstore!(
            Val(4),
            _padd(cp, 0 * ldc + 4),
            _vadd(_vload(Val(4), _padd(cp, 0 * ldc + 4)), c01),
        )
        _vstore!(Val(4), _padd(cp, 1 * ldc), _vadd(_vload(Val(4), _padd(cp, 1 * ldc)), c10))
        _vstore!(
            Val(4),
            _padd(cp, 1 * ldc + 4),
            _vadd(_vload(Val(4), _padd(cp, 1 * ldc + 4)), c11),
        )
        _vstore!(Val(4), _padd(cp, 2 * ldc), _vadd(_vload(Val(4), _padd(cp, 2 * ldc)), c20))
        _vstore!(
            Val(4),
            _padd(cp, 2 * ldc + 4),
            _vadd(_vload(Val(4), _padd(cp, 2 * ldc + 4)), c21),
        )
        _vstore!(Val(4), _padd(cp, 3 * ldc), _vadd(_vload(Val(4), _padd(cp, 3 * ldc)), c30))
        _vstore!(
            Val(4),
            _padd(cp, 3 * ldc + 4),
            _vadd(_vload(Val(4), _padd(cp, 3 * ldc + 4)), c31),
        )
    else
        vals = ((c00, c01), (c10, c11), (c20, c21), (c30, c31))
        for r in 0:3
            d = _padd(cp, r * ldc)
            _vstore!(Val(4), d, _vadd(_vscale(beta, _vload(Val(4), d)), vals[r + 1][1]))
            _vstore!(
                Val(4),
                _padd(d, 4),
                _vadd(_vscale(beta, _vload(Val(4), _padd(d, 4))), vals[r + 1][2]),
            )
        end
    end
    return nothing
end

@inline function _tiny8_nn_f64!(
    c::Ptr{Float64},
    ldc::Int,
    a::Ptr{Float64},
    lda::Int,
    b::Ptr{Float64},
    ldb::Int,
    alpha::Float64,
    beta::Float64,
)
    _tiny8_nn_f64_block!(c, ldc, a, lda, b, ldb, alpha, beta, 0)
    _tiny8_nn_f64_block!(c, ldc, a, lda, b, ldb, alpha, beta, 4)
    return nothing
end

@inline function _direct_gemm_nt!(
    ::Type{T},
    c::Ptr{T},
    ldc::Int,
    a::Ptr{T},
    lda::Int,
    b::Ptr{T},
    ldb::Int,
    m::Int,
    n::Int,
    k::Int,
    alpha::T,
    beta::T,
    atr::Bool,
    tmp::Ptr{T},
) where {T}
    # Transpose one panel at a time so the transposed B panel stays hot in L1
    # while all m rows consume it. Panels of whole 8x8 blocks are inlined;
    # other shapes use the out-of-line `_transpose_panel!` (8x8/4x4 blocks
    # plus scalar edges), which also stages the whole narrow B for the
    # threaded row split.
    # Panels match the widest direct tile (AVX-512: 24 f64 / 32 f32 columns)
    # so it is not split into narrower tiles; each panel needs only `w*k` of
    # scratch, within the caller's column range. Otherwise panels are whole
    # 8x8 transpose blocks and NR tiles (24 f64 / 16 f32). This intentionally
    # differs from Zig's `Direct.runSerial`/`runRange` (`@max(nr, 16)` with a
    # target-derived `nr`): the edge-tile split, and so the last-bit rounding
    # of edge columns, may differ between backends.
    panel = _HAS_AVX512[] ? (T === Float64 ? 24 : 32) : lcm(_nr(T), 8)
    S = sizeof(T)
    jj = 0
    while jj < n
        w = min(panel, n - jj)
        bp = _padd(b, jj * ldb)
        if (w & 7) == 0 && (k & 7) == 0
            p0 = 0
            while p0 < k
                j8 = 0
                while j8 < w
                    if T === Float64
                        _transpose8x8_f64!(
                            _padd(bp, j8 * ldb + p0),
                            ldb * S,
                            _padd(tmp, p0 * w + j8),
                            w * S,
                        )
                    else
                        _transpose8x8_f32!(
                            _padd(bp, j8 * ldb + p0),
                            ldb * S,
                            _padd(tmp, p0 * w + j8),
                            w * S,
                        )
                    end
                    j8 += 8
                end
                p0 += 8
            end
        else
            _transpose_panel!(T, tmp, bp, ldb, w, k)
        end
        if atr
            _direct_gemm_bn!(
                T, _padd(c, jj), ldc, a, lda, tmp, w, m, w, k, alpha, beta, Val(true)
            )
        else
            _direct_gemm_bn!(
                T, _padd(c, jj), ldc, a, lda, tmp, w, m, w, k, alpha, beta, Val(false)
            )
        end
        jj += w
    end
    return nothing
end

@inline function _direct_gemm!(
    ::Type{T},
    c::Ptr{T},
    ldc::Int,
    a::Ptr{T},
    lda::Int,
    b::Ptr{T},
    ldb::Int,
    m::Int,
    n::Int,
    k::Int,
    alpha::T,
    beta::T,
    atr::Bool,
    btr::Bool,
    tmp::Ptr{T},
) where {T}
    if btr
        _direct_gemm_nt!(T, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, atr, tmp)
    else
        if atr
            _direct_gemm_bn!(T, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, Val(true))
        else
            _direct_gemm_bn!(T, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, Val(false))
        end
    end
    return nothing
end

function _direct_gemm_threaded!(
    ::Type{T},
    c::Ptr{T},
    ldc::Int,
    a::Ptr{T},
    lda::Int,
    b::Ptr{T},
    ldb::Int,
    m::Int,
    n::Int,
    k::Int,
    alpha::T,
    beta::T,
    atr::Bool,
    btr::Bool,
    tmp::Ptr{T},
    tmp_len::Int,
    nt::Int,
) where {T}
    VW = _vw(T)
    NR2 = 2 * VW
    tiles = cld(n, NR2)
    work = 2.0 * m * n * k
    rtiles = cld(m, 16)
    if tiles < nt && rtiles > tiles
        # Narrow n: split rows instead. Every element's arithmetic is
        # independent of the row block it lands in, so results match a
        # serial run bitwise.
        nw = _choose_workers(nt, m, _thread_wake_work(T), work, rtiles)
        nw >= 2 || return false
        btr && (widemul(n, k) <= tmp_len || return false)
        if btr
            _transpose_panel!(T, tmp, b, ldb, n, k)
        end
        bb = btr ? tmp : b
        lb = btr ? n : ldb
        rt = cld(m, 4)
        let nw = nw
            _run_parallel_workers(
                nw,
                t -> begin
                    r0 = div(rt * t, nw) * 4
                    r1 = min(m, div(rt * (t + 1), nw) * 4)
                    if r0 < r1
                        ap = atr ? _padd(a, r0) : _padd(a, r0 * lda)
                        _direct_gemm_bn!(
                            T,
                            _padd(c, r0 * ldc),
                            ldc,
                            ap,
                            lda,
                            bb,
                            lb,
                            r1 - r0,
                            n,
                            k,
                            alpha,
                            beta,
                            Val(atr),
                        )
                    end
                end,
            )
        end
        return true
    end
    tiles >= 2 || return false
    nw = _choose_workers(nt, n, _thread_wake_work(T), work, tiles)
    nw >= 2 || return false
    # Transposed-B scratch: worker columns c0:c1 use the disjoint region
    # `tmp[c0*k .. c1*k)`, so the total is `n*k` for every worker count.
    btr && (widemul(n, k) <= tmp_len || return false)
    let nw = nw
        _run_parallel_workers(
            nw,
            t -> begin
                t0 = div(tiles * t, nw)
                t1 = div(tiles * (t + 1), nw)
                c0 = t0 * NR2
                c1 = min(n, t1 * NR2)
                if c0 < c1
                    nc = c1 - c0
                    cp = _padd(c, c0)
                    if btr
                        bp = _padd(tmp, c0 * k)
                        _direct_gemm_nt!(
                            T,
                            cp,
                            ldc,
                            a,
                            lda,
                            _padd(b, c0 * ldb),
                            ldb,
                            m,
                            nc,
                            k,
                            alpha,
                            beta,
                            atr,
                            bp,
                        )
                    else
                        _direct_gemm_bn!(
                            T,
                            cp,
                            ldc,
                            a,
                            lda,
                            _padd(b, c0),
                            ldb,
                            m,
                            nc,
                            k,
                            alpha,
                            beta,
                            Val(atr),
                        )
                    end
                end
            end,
        )
    end
    return true
end

# Work threshold below which unpacked SIMD tiles beat packing. Float32 direct
# tiles stay cache-resident through 512^3; Float64 ones only through 256^3.
# The Float64 limit is the same on AVX-512 hosts: double-pumped AVX-512 clients
# (e.g. Tiger Lake) do not gain from the wider direct tiles at 512^3, and their
# repeated A-panel reads lose to the packed path, so 512^3 and larger products
# should pack there too (matching the Zig backend).
@inline _direct_work_limit(::Type{Float64}) = 1 << 24
@inline _direct_work_limit(::Type{Float32}) = _HAS_AVX512[] ? (1 << 28) : (1 << 27)
# Transposed-B staging capacity of the direct path: the packed-A/packed-B part
# of a single-thread workspace's B buffer (every workspace is at least this
# large). It excludes the deeper packed-B/direct-A term of `_b_need` so it
# matches Zig's `Direct.btr_len`.
@inline _direct_btr_len(::Type{T}) where {T} = _b_need_packed(T, 1)

@noinline function _gemm_core_zero_alpha!(
    ::Type{T}, C::AbstractVector{T}, lci::Int, mi::Int, ni::Int, b::T
) where {T}
    GC.@preserve C begin
        _scale_full!(T, pointer(C), lci, mi, ni, b)
    end
    return nothing
end

@noinline function _gemm_core_blocked!(
    ws::Workspace{T},
    C::AbstractVector{T},
    lci::Int,
    A::AbstractVector{T},
    lai::Int,
    atr::Bool,
    acj::Bool,
    B::AbstractVector{T},
    lbi::Int,
    btr::Bool,
    bcj::Bool,
    mi::Int,
    ni::Int,
    ki::Int,
    a::T,
    b::T,
    nt::Int,
) where {T}
    GC.@preserve C A B ws begin
        cptr = pointer(C)
        _scale_full!(T, cptr, lci, mi, ni, b)
        ctx = _GemmCtx{T}(
            cptr,
            lci,
            pointer(A),
            lai,
            atr,
            acj,
            false,
            false,
            pointer(B),
            lbi,
            btr,
            bcj,
            false,
            false,
            mi,
            ni,
            ki,
            a,
            0,
            false,
            pointer(ws.a),
            pointer(ws.b),
        )
        _gemm_packed_core!(ctx, nt)
    end
    return C
end

# Flag-based GEMM core shared by the flat-buffer and layout-matrix entry
# points: C = alpha * op(A) * op(B) + beta * C with row-major storage and
# independent transpose/conjugate flags per operand (so conjugation without
# transposition is representable). Arguments are already validated.
@inline function _gemm_core!(
    ws::Workspace{T},
    C::AbstractVector{T},
    lci::Int,
    A::AbstractVector{T},
    lai::Int,
    atr::Bool,
    acj::Bool,
    B::AbstractVector{T},
    lbi::Int,
    btr::Bool,
    bcj::Bool,
    mi::Int,
    ni::Int,
    ki::Int,
    a::T,
    b::T,
    nt::Int,
) where {T}
    (mi == 0 || ni == 0) && return C
    if !_use_packed(T, C, A, B)
        _gemm_generic!(T, C, lci, A, lai, B, lbi, mi, ni, ki, a, b, atr, acj, btr, bcj, nt)
        return C
    end
    if ki == 0 || iszero(a)
        _gemm_core_zero_alpha!(T, C, lci, mi, ni, b)
        return C
    end
    if _is_real_simd(T)
        work = widemul(mi, ni) * ki
        tlen = _direct_btr_len(T)
        if work <= _direct_work_limit(T) && (!btr || ki <= tlen)
            # A transposed B is staged in column blocks sized from the
            # smallest possible workspace, so the path taken and every
            # column's arithmetic are independent of the workspace's thread
            # count (results stay bitwise identical).
            bw = ni
            if btr && widemul(ni, ki) > tlen
                bw = tlen ÷ ki
                nr2 = 2 * _vw(T)
                bw >= nr2 && (bw -= bw % nr2)
            end
            GC.@preserve C A B ws begin
                cptr = pointer(C)
                j0 = 0
                while j0 < ni
                    w = min(bw, ni - j0)
                    cj = _padd(cptr, j0)
                    bj = _padd(pointer(B), btr ? j0 * lbi : j0)
                    if !(
                        nt > 1 && _direct_gemm_threaded!(
                            T,
                            cj,
                            lci,
                            pointer(A),
                            lai,
                            bj,
                            lbi,
                            mi,
                            w,
                            ki,
                            a,
                            b,
                            atr,
                            btr,
                            pointer(ws.b),
                            tlen,
                            nt,
                        )
                    )
                        _direct_gemm!(
                            T,
                            cj,
                            lci,
                            pointer(A),
                            lai,
                            bj,
                            lbi,
                            mi,
                            w,
                            ki,
                            a,
                            b,
                            atr,
                            btr,
                            pointer(ws.b),
                        )
                    end
                    j0 += w
                end
            end
            return C
        end
    end
    return _gemm_core_blocked!(
        ws, C, lci, A, lai, atr, acj, B, lbi, btr, bcj, mi, ni, ki, a, b, nt
    )
end

@inline function gemm_nn!(
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    B::AbstractVector{T},
    ldb::Integer,
    m::Integer,
    n::Integer,
    k::Integer,
    alpha=one(T),
    beta=zero(T);
    threads::Integer=1,
) where {T}
    mi, ni, ki = Int(m), Int(n), Int(k)
    lci, lai, lbi = Int(ldc), Int(lda), Int(ldb)
    _check_gemm_trans(C, lci, A, lai, B, lbi, mi, ni, ki, 0, 0)
    a = T(alpha)
    b = T(beta)
    nt = _resolve_threads(ws, threads)
    if _is_real_simd(T) &&
        _use_packed(T, C, A, B) &&
        nt == 1 &&
        mi == 8 &&
        ni == 8 &&
        ki == 8 &&
        !iszero(a)
        GC.@preserve C A B begin
            if T === Float64
                _tiny8_nn_f64!(pointer(C), lci, pointer(A), lai, pointer(B), lbi, a, b)
            else
                _tiny8_nn_f32!(pointer(C), lci, pointer(A), lai, pointer(B), lbi, a, b)
            end
        end
        return C
    end
    if _is_real_simd(T) &&
        _use_packed(T, C, A, B) &&
        nt == 1 &&
        mi > 0 &&
        ni > 0 &&
        ki > 0 &&
        !iszero(a) &&
        mi <= 64 &&
        ni <= 64 &&
        ki <= 64
        GC.@preserve C A B begin
            _direct_gemm_bn!(
                T,
                pointer(C),
                lci,
                pointer(A),
                lai,
                pointer(B),
                lbi,
                mi,
                ni,
                ki,
                a,
                b,
                Val(false),
            )
        end
        return C
    end
    return _gemm_core!(
        ws, C, lci, A, lai, false, false, B, lbi, false, false, mi, ni, ki, a, b, nt
    )
end

@inline function gemm_nt!(
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    B::AbstractVector{T},
    ldb::Integer,
    m::Integer,
    n::Integer,
    k::Integer,
    alpha=one(T),
    beta=zero(T);
    threads::Integer=1,
) where {T}
    mi, ni, ki = Int(m), Int(n), Int(k)
    lci, lai, lbi = Int(ldc), Int(lda), Int(ldb)
    _check_gemm_trans(C, lci, A, lai, B, lbi, mi, ni, ki, 0, 1)
    a = T(alpha)
    b = T(beta)
    nt = _resolve_threads(ws, threads)
    if _is_real_simd(T) &&
        _use_packed(T, C, A, B) &&
        nt == 1 &&
        mi == 8 &&
        ni == 8 &&
        ki == 8 &&
        !iszero(a)
        GC.@preserve C A B ws begin
            if T === Float64
                _transpose8x8_f64!(pointer(B), lbi * 8, pointer(ws.b), 8 * 8)
                _tiny8_nn_f64!(pointer(C), lci, pointer(A), lai, pointer(ws.b), 8, a, b)
            else
                _transpose8x8_f32!(pointer(B), lbi * 4, pointer(ws.b), 8 * 4)
                _tiny8_nn_f32!(pointer(C), lci, pointer(A), lai, pointer(ws.b), 8, a, b)
            end
        end
        return C
    end
    if _is_real_simd(T) &&
        _use_packed(T, C, A, B) &&
        nt == 1 &&
        mi > 0 &&
        ni > 0 &&
        ki > 0 &&
        !iszero(a) &&
        mi <= 64 &&
        ni <= 64 &&
        ki <= 64
        GC.@preserve C A B ws begin
            _direct_gemm_nt!(
                T,
                pointer(C),
                lci,
                pointer(A),
                lai,
                pointer(B),
                lbi,
                mi,
                ni,
                ki,
                a,
                b,
                false,
                pointer(ws.b),
            )
        end
        return C
    end
    return _gemm_core!(
        ws, C, lci, A, lai, false, false, B, lbi, true, false, mi, ni, ki, a, b, nt
    )
end

function gemm_tn!(
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    B::AbstractVector{T},
    ldb::Integer,
    m::Integer,
    n::Integer,
    k::Integer,
    alpha=one(T),
    beta=zero(T);
    threads::Integer=1,
) where {T}
    return gemm!(
        ws,
        C,
        ldc,
        A,
        lda,
        B,
        ldb,
        m,
        n,
        k,
        alpha,
        beta;
        transa='T',
        transb='N',
        threads=threads,
    )
end

function gemm_tt!(
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    B::AbstractVector{T},
    ldb::Integer,
    m::Integer,
    n::Integer,
    k::Integer,
    alpha=one(T),
    beta=zero(T);
    threads::Integer=1,
) where {T}
    return gemm!(
        ws,
        C,
        ldc,
        A,
        lda,
        B,
        ldb,
        m,
        n,
        k,
        alpha,
        beta;
        transa='T',
        transb='T',
        threads=threads,
    )
end

# ---------------------------------------------------------------------------
# Symmetric / Hermitian rank-k updates
# ---------------------------------------------------------------------------

function _scale_tri_generic!(
    ::Type{T}, C::AbstractVector{T}, ldc::Int, n::Int, beta::T, upper::Bool
) where {T}
    beta == one(T) && return nothing
    @inbounds for i in 0:(n - 1)
        jr = upper ? (i:(n - 1)) : (0:i)
        for j in jr
            idx = i * ldc + j + 1
            C[idx] = iszero(beta) ? zero(T) : beta * C[idx]
        end
    end
    return nothing
end

function syrk!(
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    n::Integer,
    k::Integer,
    alpha=one(T),
    beta=zero(T);
    uplo::Char='L',
    trans::Char='N',
    threads::Integer=1,
) where {T}
    ni, ki = Int(n), Int(k)
    lci, lai = Int(ldc), Int(lda)
    trc = _trans_code(trans)
    # Real scalars: 'C' is a synonym for 'T' (as in reference BLAS).
    trc == 2 && !(T <: Complex) && (trc = 1)
    trc == 2 && throw(ArgumentError("SYRK trans must be 'N' or 'T' for complex scalars"))
    upper = uplo == 'U' || uplo == 'u'
    (uplo == 'L' || uplo == 'l' || upper) || throw(ArgumentError("uplo must be 'L' or 'U'"))
    _check_syrk_trans(C, lci, A, lai, ni, ki, trc)
    a = T(alpha)
    b = T(beta)
    nt = _resolve_threads(ws, threads)
    trT = trc == 1
    return _rankk_core!(
        ws, C, lci, ni, ki, b, upper, false, nt, A, lai, trT, false, A, lai, trT, false, a
    )
end

function syrk_lower!(
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    n::Integer,
    k::Integer,
    alpha=one(T),
    beta=zero(T);
    threads::Integer=1,
) where {T}
    return syrk!(
        ws, C, ldc, A, lda, n, k, alpha, beta; uplo='L', trans='N', threads=threads
    )
end

function syrk_upper!(
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    n::Integer,
    k::Integer,
    alpha=one(T),
    beta=zero(T);
    threads::Integer=1,
) where {T}
    return syrk!(
        ws, C, ldc, A, lda, n, k, alpha, beta; uplo='U', trans='N', threads=threads
    )
end

function syr2k!(
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    B::AbstractVector{T},
    ldb::Integer,
    n::Integer,
    k::Integer,
    alpha=one(T),
    beta=zero(T);
    uplo::Char='L',
    trans::Char='N',
    threads::Integer=1,
) where {T}
    ni, ki = Int(n), Int(k)
    lci, lai, lbi = Int(ldc), Int(lda), Int(ldb)
    trc = _trans_code(trans)
    # Real scalars: 'C' is a synonym for 'T' (as in reference BLAS).
    trc == 2 && !(T <: Complex) && (trc = 1)
    trc == 2 && throw(ArgumentError("SYR2K trans must be 'N' or 'T' for complex scalars"))
    upper = uplo == 'U' || uplo == 'u'
    (uplo == 'L' || uplo == 'l' || upper) || throw(ArgumentError("uplo must be 'L' or 'U'"))
    _check_syr2k_trans(C, lci, A, lai, B, lbi, ni, ki, trc)
    a = T(alpha)
    b = T(beta)
    nt = _resolve_threads(ws, threads)
    ni == 0 && return C
    trT = trc == 1
    return _rankk_core!(
        ws,
        C,
        lci,
        ni,
        ki,
        b,
        upper,
        false,
        nt,
        A,
        lai,
        trT,
        false,
        B,
        lbi,
        trT,
        false,
        a,
        B,
        lbi,
        trT,
        false,
        A,
        lai,
        trT,
        false,
        a,
    )
end

function herk!(
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    n::Integer,
    k::Integer,
    alpha=one(real(T)),
    beta=zero(real(T));
    uplo::Char='L',
    trans::Char='N',
    threads::Integer=1,
) where {T}
    ni, ki = Int(n), Int(k)
    lci, lai = Int(ldc), Int(lda)
    trc = _trans_code(trans)
    upper = uplo == 'U' || uplo == 'u'
    (uplo == 'L' || uplo == 'l' || upper) || throw(ArgumentError("uplo must be 'L' or 'U'"))
    # Standard HERK accepts N/C; for real scalars T is identical to C. A plain
    # transpose is rejected for complex scalars rather than treated as C.
    (T <: Complex && trc == 1) &&
        throw(ArgumentError("HERK trans must be 'N' or 'C' for complex scalars"))
    _check_syrk_trans(C, lci, A, lai, ni, ki, trc == 0 ? 0 : 1)
    (isreal(alpha) && isreal(beta)) ||
        throw(ArgumentError("HERK alpha and beta must be real"))
    ar = convert(real(T), real(alpha))
    br = convert(real(T), real(beta))
    a = T(ar)
    b = T(br)
    nt = _resolve_threads(ws, threads)
    ni == 0 && return C
    # Reference BLAS leaves C untouched (diagonal included) in this case.
    (ki == 0 || iszero(a)) && isone(b) && return C
    trC = trc != 0
    return _rankk_core!(
        ws, C, lci, ni, ki, b, upper, true, nt, A, lai, trC, trC, A, lai, trC, !trC, a
    )
end

function her2k!(
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    B::AbstractVector{T},
    ldb::Integer,
    n::Integer,
    k::Integer,
    alpha=one(T),
    beta=zero(real(T));
    uplo::Char='L',
    trans::Char='N',
    threads::Integer=1,
) where {T}
    ni, ki = Int(n), Int(k)
    lci, lai, lbi = Int(ldc), Int(lda), Int(ldb)
    trc = _trans_code(trans)
    upper = uplo == 'U' || uplo == 'u'
    (uplo == 'L' || uplo == 'l' || upper) || throw(ArgumentError("uplo must be 'L' or 'U'"))
    (T <: Complex && trc == 1) &&
        throw(ArgumentError("HER2K trans must be 'N' or 'C' for complex scalars"))
    _check_syr2k_trans(C, lci, A, lai, B, lbi, ni, ki, trc == 0 ? 0 : 1)
    isreal(beta) || throw(ArgumentError("HER2K beta must be real"))
    a = T(alpha)
    br = convert(real(T), real(beta))
    b = T(br)
    nt = _resolve_threads(ws, threads)
    ni == 0 && return C
    # Reference BLAS leaves C untouched (diagonal included) in this case.
    (ki == 0 || iszero(a)) && isone(b) && return C
    trC = trc != 0
    return _rankk_core!(
        ws,
        C,
        lci,
        ni,
        ki,
        b,
        upper,
        true,
        nt,
        A,
        lai,
        trC,
        trC,
        B,
        lbi,
        trC,
        !trC,
        a,
        B,
        lbi,
        trC,
        trC,
        A,
        lai,
        trC,
        !trC,
        _cj(a),
    )
end

# Flag-based rank-k core shared by SYRK/SYR2K/HERK/HER2K (flat-buffer and
# layout-matrix entry points):
#   C = beta*C + a1 * X1 * Y1ᵀ (+ a2 * X2 * Y2ᵀ)   on the `upper`/lower triangle,
# where every logical n×k operand is read from row-major storage with its own
# transpose/conjugate flags. `herm` projects the diagonal onto the reals.
# Arguments are already validated.
function _rankk_core!(
    ws::Workspace{T},
    C::AbstractVector{T},
    lci::Int,
    ni::Int,
    ki::Int,
    b::T,
    upper::Bool,
    herm::Bool,
    nt::Int,
    X1::AbstractVector{T},
    lx1::Int,
    x1tr::Bool,
    x1cj::Bool,
    Y1::AbstractVector{T},
    ly1::Int,
    y1tr::Bool,
    y1cj::Bool,
    a1::T,
    X2::Union{Nothing,AbstractVector{T}}=nothing,
    lx2::Int=0,
    x2tr::Bool=false,
    x2cj::Bool=false,
    Y2::Union{Nothing,AbstractVector{T}}=nothing,
    ly2::Int=0,
    y2tr::Bool=false,
    y2cj::Bool=false,
    a2::T=zero(T),
) where {T}
    ni == 0 && return C
    two = X2 !== nothing
    if !(two ? _use_packed(T, C, X1, Y1, X2, Y2) : _use_packed(T, C, X1, Y1))
        if ki == 0 || iszero(a1)
            _scale_tri_generic!(T, C, lci, ni, b, upper)
        elseif two
            _rankk2_generic!(
                T,
                C,
                lci,
                X1,
                lx1,
                x1tr,
                x1cj,
                Y1,
                ly1,
                y1tr,
                y1cj,
                X2,
                lx2,
                x2tr,
                x2cj,
                Y2,
                ly2,
                y2tr,
                y2cj,
                ni,
                ki,
                a1,
                a2,
                b,
                upper,
                nt,
            )
        else
            _rankk1_generic!(
                T,
                C,
                lci,
                X1,
                lx1,
                x1tr,
                x1cj,
                Y1,
                ly1,
                y1tr,
                y1cj,
                ni,
                ki,
                a1,
                b,
                upper,
                nt,
            )
        end
        herm && _project_hermitian_diag_generic!(T, C, lci, ni)
        return C
    end
    GC.@preserve C X1 Y1 X2 Y2 ws begin
        cptr = pointer(C)
        _scale_tri!(T, cptr, lci, ni, b, upper)
        if !(ki == 0 || iszero(a1))
            mode = upper ? 2 : 1
            # Packed operands: A = X (n×k), B = Yᵀ (k×n), so B toggles `tr`.
            ctx1 = _GemmCtx{T}(
                cptr,
                lci,
                pointer(X1),
                lx1,
                x1tr,
                x1cj,
                false,
                false,
                pointer(Y1),
                ly1,
                !y1tr,
                y1cj,
                false,
                false,
                ni,
                ni,
                ki,
                a1,
                mode,
                upper,
                pointer(ws.a),
                pointer(ws.b),
            )
            if two
                ctx2 = _GemmCtx{T}(
                    cptr,
                    lci,
                    pointer(X2),
                    lx2,
                    x2tr,
                    x2cj,
                    false,
                    false,
                    pointer(Y2),
                    ly2,
                    !y2tr,
                    y2cj,
                    false,
                    false,
                    ni,
                    ni,
                    ki,
                    a2,
                    mode,
                    upper,
                    pointer(ws.a),
                    pointer(ws.b),
                )
                _gemm_packed_core2!(ctx1, ctx2, nt)
            else
                _gemm_packed_core!(ctx1, nt)
            end
        end
        herm && _project_hermitian_diag!(T, cptr, lci, ni)
    end
    return C
end

function _project_hermitian_diag!(::Type{T}, C::Ptr{T}, ldc::Int, n::Int) where {T}
    if _is_complex_fast(T) || T <: Complex
        @inbounds for i in 0:(n - 1)
            p = _padd(C, i * ldc + i)
            unsafe_store!(p, _project_real(unsafe_load(p)))
        end
    end
    return nothing
end

function _project_hermitian_diag_generic!(
    ::Type{T}, C::AbstractVector{T}, ldc::Int, n::Int
) where {T}
    if T <: Complex
        @inbounds for i in 0:(n - 1)
            idx = i * ldc + i + 1
            C[idx] = _project_real(C[idx])
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# SYMM / HEMM
# ---------------------------------------------------------------------------

function _symm_impl!(
    ::Type{T},
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    B::AbstractVector{T},
    ldb::Integer,
    m::Integer,
    n::Integer,
    alpha,
    beta,
    side::Char,
    uplo::Char,
    herm::Bool,
    threads::Integer,
) where {T}
    mi, ni = Int(m), Int(n)
    lci, lai, lbi = Int(ldc), Int(lda), Int(ldb)
    side_left = side == 'L' || side == 'l'
    (side_left || side == 'R' || side == 'r') ||
        throw(ArgumentError("side must be 'L' or 'R'"))
    upper = uplo == 'U' || uplo == 'u'
    (uplo == 'L' || uplo == 'l' || upper) || throw(ArgumentError("uplo must be 'L' or 'U'"))
    _check_symm(C, lci, A, lai, B, lbi, mi, ni; side_left=side_left)
    a = T(alpha)
    b = T(beta)
    nt = _resolve_threads(ws, threads)
    return _symm_core!(
        ws,
        C,
        lci,
        A,
        lai,
        false,
        B,
        lbi,
        false,
        false,
        mi,
        ni,
        a,
        b,
        side_left,
        upper,
        herm,
        nt,
    )
end

# Flag-based SYMM/HEMM core shared by the flat-buffer and layout-matrix entry
# points. `A` is the stored symmetric/Hermitian triangle (`upper`), optionally
# conjugated (`acj`); `B` is read with its own transpose/conjugate flags.
# Arguments are already validated.
function _symm_core!(
    ws::Workspace{T},
    C::AbstractVector{T},
    lci::Int,
    A::AbstractVector{T},
    lai::Int,
    acj::Bool,
    B::AbstractVector{T},
    lbi::Int,
    btr::Bool,
    bcj::Bool,
    mi::Int,
    ni::Int,
    a::T,
    b::T,
    side_left::Bool,
    upper::Bool,
    herm::Bool,
    nt::Int,
) where {T}
    (mi == 0 || ni == 0) && return C
    if !_use_packed(T, C, A, B)
        _symm_generic!(
            T,
            C,
            lci,
            A,
            lai,
            B,
            lbi,
            mi,
            ni,
            a,
            b,
            side_left,
            upper,
            herm,
            nt,
            acj,
            btr,
            bcj,
        )
        return C
    end
    GC.@preserve C A B ws begin
        cptr = pointer(C)
        kk = side_left ? mi : ni
        if kk == 0 || iszero(a)
            _scale_full!(T, cptr, lci, mi, ni, b)
            return C
        end
        _scale_full!(T, cptr, lci, mi, ni, b)
        if side_left
            ctx = _GemmCtx{T}(
                cptr,
                lci,
                pointer(A),
                lai,
                false,
                acj,
                true,
                herm,
                pointer(B),
                lbi,
                btr,
                bcj,
                false,
                false,
                mi,
                ni,
                kk,
                a,
                0,
                upper,
                pointer(ws.a),
                pointer(ws.b),
            )
        else
            ctx = _GemmCtx{T}(
                cptr,
                lci,
                pointer(B),
                lbi,
                btr,
                bcj,
                false,
                false,
                pointer(A),
                lai,
                false,
                acj,
                true,
                herm,
                mi,
                ni,
                kk,
                a,
                0,
                upper,
                pointer(ws.a),
                pointer(ws.b),
            )
        end
        _gemm_packed_core!(ctx, nt)
    end
    return C
end

function symm!(
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    B::AbstractVector{T},
    ldb::Integer,
    m::Integer,
    n::Integer,
    alpha=one(T),
    beta=zero(T);
    side::Char='L',
    uplo::Char='L',
    threads::Integer=1,
) where {T}
    return _symm_impl!(
        T, ws, C, ldc, A, lda, B, ldb, m, n, alpha, beta, side, uplo, false, threads
    )
end

function hemm!(
    ws::Workspace{T},
    C::AbstractVector{T},
    ldc::Integer,
    A::AbstractVector{T},
    lda::Integer,
    B::AbstractVector{T},
    ldb::Integer,
    m::Integer,
    n::Integer,
    alpha=one(T),
    beta=zero(T);
    side::Char='L',
    uplo::Char='L',
    threads::Integer=1,
) where {T}
    return _symm_impl!(
        T, ws, C, ldc, A, lda, B, ldb, m, n, alpha, beta, side, uplo, true, threads
    )
end

# ---------------------------------------------------------------------------
# TRMM / TRSM
# ---------------------------------------------------------------------------

function _trmm_left_rec!(
    ::Type{T},
    A::Ptr{T},
    lda::Int,
    B::Ptr{T},
    ldb::Int,
    m::Int,
    n::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    ap::Ptr{T},
    bp::Ptr{T},
    bcols::Int=_nc(T),
    unt::Int=1,
) where {T}
    if m <= TRSM_LEAF
        return _trmm_left_diag_block!(T, A, lda, B, ldb, 0, m, n, tr, cj, unit, upper, bp)
    end
    h = _blk_split(m)
    if !upper
        _trmm_left_rec!(
            T,
            _padd(A, h * lda + h),
            lda,
            _padd(B, h * ldb),
            ldb,
            m - h,
            n,
            tr,
            cj,
            unit,
            upper,
            ap,
            bp,
            bcols,
            unt,
        )
        ptr, ptr_tr, ptr_cj = _tri_block_left(T, A, lda, h, 0, tr, cj)
        _gemm_update!(
            T,
            _padd(B, h * ldb),
            ldb,
            ptr,
            lda,
            ptr_tr,
            ptr_cj,
            B,
            ldb,
            false,
            false,
            m - h,
            n,
            h,
            one(T),
            ap,
            bp,
            unt,
            bcols,
        )
        _trmm_left_rec!(T, A, lda, B, ldb, h, n, tr, cj, unit, upper, ap, bp, bcols, unt)
    else
        _trmm_left_rec!(T, A, lda, B, ldb, h, n, tr, cj, unit, upper, ap, bp, bcols, unt)
        ptr, ptr_tr, ptr_cj = _tri_block_left(T, A, lda, 0, h, tr, cj)
        _gemm_update!(
            T,
            B,
            ldb,
            ptr,
            lda,
            ptr_tr,
            ptr_cj,
            _padd(B, h * ldb),
            ldb,
            false,
            false,
            h,
            n,
            m - h,
            one(T),
            ap,
            bp,
            unt,
            bcols,
        )
        _trmm_left_rec!(
            T,
            _padd(A, h * lda + h),
            lda,
            _padd(B, h * ldb),
            ldb,
            m - h,
            n,
            tr,
            cj,
            unit,
            upper,
            ap,
            bp,
            bcols,
            unt,
        )
    end
    return nothing
end

function _trmm_right_rec!(
    ::Type{T},
    A::Ptr{T},
    lda::Int,
    B::Ptr{T},
    ldb::Int,
    m::Int,
    n::Int,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    ap::Ptr{T},
    bp::Ptr{T},
    bcols::Int=_nc(T),
    unt::Int=1,
) where {T}
    if n <= TRSM_LEAF
        return _trmm_right_diag_block!(T, A, lda, B, ldb, m, 0, n, tr, cj, unit, upper)
    end
    h = _blk_split(n)
    if !upper
        _trmm_right_rec!(T, A, lda, B, ldb, m, h, tr, cj, unit, upper, ap, bp, bcols, unt)
        ptr, ptr_tr, ptr_cj = _tri_block_right(T, A, lda, h, 0, tr, cj)
        _gemm_update!(
            T,
            B,
            ldb,
            _padd(B, h),
            ldb,
            false,
            false,
            ptr,
            lda,
            ptr_tr,
            ptr_cj,
            m,
            h,
            n - h,
            one(T),
            ap,
            bp,
            unt,
            bcols,
        )
        _trmm_right_rec!(
            T,
            _padd(A, h * lda + h),
            lda,
            _padd(B, h),
            ldb,
            m,
            n - h,
            tr,
            cj,
            unit,
            upper,
            ap,
            bp,
            bcols,
            unt,
        )
    else
        _trmm_right_rec!(
            T,
            _padd(A, h * lda + h),
            lda,
            _padd(B, h),
            ldb,
            m,
            n - h,
            tr,
            cj,
            unit,
            upper,
            ap,
            bp,
            bcols,
            unt,
        )
        ptr, ptr_tr, ptr_cj = _tri_block_right(T, A, lda, 0, h, tr, cj)
        _gemm_update!(
            T,
            _padd(B, h),
            ldb,
            B,
            ldb,
            false,
            false,
            ptr,
            lda,
            ptr_tr,
            ptr_cj,
            m,
            n - h,
            h,
            one(T),
            ap,
            bp,
            unt,
            bcols,
        )
        _trmm_right_rec!(T, A, lda, B, ldb, m, h, tr, cj, unit, upper, ap, bp, bcols, unt)
    end
    return nothing
end

@inline function _copy_tri_panel!(
    ::Type{T}, dst::Ptr{T}, ldd::Int, src::Ptr{T}, lds::Int, rows::Int, cols::Int
) where {T}
    if _is_real_simd(T) || _is_complex_fast(T)
        R = _real_type(T)
        VW = _is_complex_fast(T) ? _rvw(T) : _vw(T)
        RS = _is_complex_fast(T) ? 2 : 1
        tot = cols * RS
        dp = _as_realptr(R, dst)
        sp = _as_realptr(R, src)
        r = 0
        while r < rows
            drow = _padd(dp, r * ldd * RS)
            srow = _padd(sp, r * lds * RS)
            c = 0
            while c + VW <= tot
                _vstore!(Val(VW), _padd(drow, c), _vload(Val(VW), _padd(srow, c)))
                c += VW
            end
            while c < tot
                unsafe_store!(drow, unsafe_load(srow, c + 1), c + 1)
                c += 1
            end
            r += 1
        end
    else
        r = 0
        while r < rows
            drow = _padd(dst, r * ldd)
            srow = _padd(src, r * lds)
            c = 0
            while c < cols
                unsafe_store!(drow, unsafe_load(srow, c + 1), c + 1)
                c += 1
            end
            r += 1
        end
    end
    return nothing
end

# Column alignment of left-side TRSM/TRMM thread strips: real kernels round
# identically at every width, while complex strips align to their smallest
# vector block (8 columns) so worker strips match the serial kernel paths.
@inline _tri_left_align(::Type{ComplexF64}) = 8
@inline _tri_left_align(::Type{ComplexF32}) = 8
@inline _tri_left_align(::Type) = 1

function _tri_threaded!(
    ::Type{T},
    ws::Workspace{T},
    A::AbstractVector{T},
    lda::Integer,
    X::AbstractVector{T},
    ldx::Integer,
    m::Int,
    n::Int,
    side_left::Bool,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    upper::Bool,
    nt::Int,
    trmm::Bool,
) where {T}
    apbase = pointer(ws.a)
    bpbase = pointer(ws.b)
    MCv = _mc(T)
    NCv = _nc(T)
    NRv = _nr(T)
    KCPT = _kcp(T)
    # Not worth spawning tasks for small solves (cf. Zig's MIN_PANEL).
    widemul(m, n) * (side_left ? m : n) < 2 * _MIN_THREAD_WORK && (nt = 1)
    # Too few RHS columns (left) or rows (right) to split well: solve serially
    # but run the trailing GEMM updates threaded.
    unt = nt > 1 && (side_left ? n < 8 * nt : m < nt) ? nt : 1
    if nt > 1 && unt == 1
        work = side_left ? Float64(m) * m * n : Float64(m) * n * n
        split_dim = side_left ? n : m
        nt = _choose_workers(nt, split_dim, _thread_wake_work(T), work, nt)
    end
    if nt <= 1 || unt > 1
        if trmm
            if side_left
                _trmm_left_rec!(
                    T,
                    pointer(A),
                    Int(lda),
                    pointer(X),
                    Int(ldx),
                    m,
                    n,
                    tr,
                    cj,
                    unit,
                    upper,
                    apbase,
                    bpbase,
                    NCv,
                    unt,
                )
            else
                _trmm_right_rec!(
                    T,
                    pointer(A),
                    Int(lda),
                    pointer(X),
                    Int(ldx),
                    m,
                    n,
                    tr,
                    cj,
                    unit,
                    upper,
                    apbase,
                    bpbase,
                    NCv,
                    unt,
                )
            end
        else
            if side_left
                _trsm_left_rec!(
                    T,
                    pointer(A),
                    Int(lda),
                    pointer(X),
                    Int(ldx),
                    m,
                    n,
                    tr,
                    cj,
                    unit,
                    upper,
                    apbase,
                    bpbase,
                    NCv,
                    unt,
                )
            else
                _trsm_right_rec!(
                    T,
                    pointer(A),
                    Int(lda),
                    pointer(X),
                    Int(ldx),
                    m,
                    n,
                    tr,
                    cj,
                    unit,
                    upper,
                    apbase,
                    bpbase,
                    NCv,
                    unt,
                )
            end
        end
        return nothing
    end
    if side_left
        # Split columns of X; chunks bounded by NC so per-worker B panels fit.
        # Narrow per-worker column panels are copied into compact private
        # workspace panels before solving: concurrent row-crossing updates to
        # disjoint columns of the shared X array contend on memory and slow
        # the small triangular kernels down measurably.
        #
        # Strips (and NC chunks) start on multiples of `_tri_left_align(T)`
        # columns, so every column goes through the same diagonal-block kernel
        # (vector chunk, narrower vector or scalar tail) as in a serial solve
        # and results do not depend on the thread count.
        la = _tri_left_align(T)
        ncl = max(la, (NCv ÷ la) * la)
        base = 0
        while base < n
            chunk = min(ncl, n - base)
            nworkers = min(nt, max(1, cld(chunk, 8)))
            sw = _align_up(cld(chunk, nworkers), la)
            nworkers = cld(chunk, sw)
            bstride = _align_up(sw, NRv)
            b_used = nworkers * KCPT * bstride
            priv_ok = false
            priv_base = bpbase
            if _use_packed(T) && nworkers > 1 && m > 0 && sw <= 64
                tail = length(ws.b) - b_used
                need = widemul(m, sw) * nworkers
                if tail > 0 && need <= tail
                    priv_ok = true
                    priv_base = _padd(bpbase, b_used)
                end
            end
            # Rebind reassigned locals so the closure captures plain values
            # rather than `Core.Box`es.
            let base = base, priv_ok = priv_ok, priv_base = priv_base
                _run_parallel_workers(
                    nworkers,
                    t -> begin
                        c0 = t * sw
                        if c0 < chunk
                            c1 = min(chunk, c0 + sw)
                            r = c1 - c0
                            apw = _padd(apbase, t * MCv * KCPT)
                            bpw = _padd(bpbase, t * KCPT * bstride)
                            if priv_ok
                                pbuf = _padd(priv_base, t * m * sw)
                                xsrc = _padd(pointer(X), base + c0)
                                _copy_tri_panel!(T, pbuf, sw, xsrc, Int(ldx), m, r)
                                if trmm
                                    _trmm_left_rec!(
                                        T,
                                        pointer(A),
                                        Int(lda),
                                        pbuf,
                                        sw,
                                        m,
                                        r,
                                        tr,
                                        cj,
                                        unit,
                                        upper,
                                        apw,
                                        bpw,
                                        bstride,
                                        1,
                                    )
                                else
                                    _trsm_left_rec!(
                                        T,
                                        pointer(A),
                                        Int(lda),
                                        pbuf,
                                        sw,
                                        m,
                                        r,
                                        tr,
                                        cj,
                                        unit,
                                        upper,
                                        apw,
                                        bpw,
                                        bstride,
                                        1,
                                    )
                                end
                                _copy_tri_panel!(T, xsrc, Int(ldx), pbuf, sw, m, r)
                            elseif trmm
                                _trmm_left_rec!(
                                    T,
                                    pointer(A),
                                    Int(lda),
                                    _padd(pointer(X), base + c0),
                                    Int(ldx),
                                    m,
                                    r,
                                    tr,
                                    cj,
                                    unit,
                                    upper,
                                    apw,
                                    bpw,
                                    bstride,
                                    1,
                                )
                            else
                                _trsm_left_rec!(
                                    T,
                                    pointer(A),
                                    Int(lda),
                                    _padd(pointer(X), base + c0),
                                    Int(ldx),
                                    m,
                                    r,
                                    tr,
                                    cj,
                                    unit,
                                    upper,
                                    apw,
                                    bpw,
                                    bstride,
                                    1,
                                )
                            end
                        end
                    end,
                )
            end
            base += chunk
        end
    else
        # Split rows of X. Each task owns a `segcols`-wide packed-B slot, and
        # its GEMM updates are chunked to that width (see `_gemm_update!`).
        segcols = _tri_segcols(T)
        Tb = cld(m, NB_TRSM_R)
        nworkers = min(nt, max(1, Tb))
        qb = div(Tb, nworkers)
        rb = rem(Tb, nworkers)
        _run_parallel_workers(
            nworkers,
            t -> begin
                b0 = t * qb + min(t, rb)
                nb = qb + (t < rb ? 1 : 0)
                r0 = b0 * NB_TRSM_R
                if nb > 0 && r0 < m
                    r = min(nb * NB_TRSM_R, m - r0)
                    apw = _padd(apbase, t * MCv * KCPT)
                    bpw = _padd(bpbase, t * KCPT * segcols)
                    if trmm
                        _trmm_right_rec!(
                            T,
                            pointer(A),
                            Int(lda),
                            _padd(pointer(X), r0 * Int(ldx)),
                            Int(ldx),
                            r,
                            n,
                            tr,
                            cj,
                            unit,
                            upper,
                            apw,
                            bpw,
                            segcols,
                        )
                    else
                        _trsm_right_rec!(
                            T,
                            pointer(A),
                            Int(lda),
                            _padd(pointer(X), r0 * Int(ldx)),
                            Int(ldx),
                            r,
                            n,
                            tr,
                            cj,
                            unit,
                            upper,
                            apw,
                            bpw,
                            segcols,
                        )
                    end
                end
            end,
        )
    end
    return nothing
end

# Flag-based TRMM/TRSM core shared by the flat-buffer and layout-matrix entry
# points: X = alpha * op(A) * X (left) or alpha * X * op(A) (right), solved
# in place for TRSM. `upper_stored` is the stored triangle of A; `tr`/`cj` are
# independent, so conjugation without transposition is supported. Arguments
# are already validated.
function _tri_core!(
    ws::Workspace{T},
    A::AbstractVector{T},
    lai::Int,
    X::AbstractVector{T},
    lxi::Int,
    mi::Int,
    ni::Int,
    a::T,
    side_left::Bool,
    upper_stored::Bool,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    nt::Int,
    is_trmm::Bool,
) where {T}
    (mi == 0 || ni == 0) && return X
    upper = tr ? !upper_stored : upper_stored
    if !_use_packed(T, A, X)
        if is_trmm
            if !iszero(a)
                _trmm_generic_direct!(
                    T, A, lai, X, lxi, mi, ni, a, side_left, upper, tr, cj, unit
                )
            else
                @inbounds for i in 0:(mi - 1), j in 0:(ni - 1)
                    X[i * lxi + j + 1] = zero(T)
                end
            end
        else
            _trsm_generic!(T, A, lai, X, lxi, mi, ni, a, side_left, upper, tr, cj, unit)
        end
        return X
    end
    GC.@preserve A X ws begin
        xptr = pointer(X)
        if iszero(a)
            _scale_full!(T, xptr, lxi, mi, ni, zero(T))
            return X
        end
        if a != one(T)
            _scale_full!(T, xptr, lxi, mi, ni, a)
        end
        _tri_threaded!(
            T, ws, A, lai, X, lxi, mi, ni, side_left, tr, cj, unit, upper, nt, is_trmm
        )
    end
    return X
end

function trmm!(
    ws::Workspace{T},
    A::AbstractVector{T},
    lda::Integer,
    B::AbstractVector{T},
    ldb::Integer,
    m::Integer,
    n::Integer,
    alpha=one(T);
    side::Char='L',
    uplo::Char='L',
    transa::Char='N',
    diag::Char='N',
    threads::Integer=1,
) where {T}
    mi, ni = Int(m), Int(n)
    lai, lbi = Int(lda), Int(ldb)
    side_left = side == 'L' || side == 'l'
    (side_left || side == 'R' || side == 'r') ||
        throw(ArgumentError("side must be 'L' or 'R'"))
    upper_stored = uplo == 'U' || uplo == 'u'
    (uplo == 'L' || uplo == 'l' || upper_stored) ||
        throw(ArgumentError("uplo must be 'L' or 'U'"))
    trc = _trans_code(transa)
    unit = diag == 'U' || diag == 'u'
    (diag == 'N' || diag == 'n' || unit) || throw(ArgumentError("diag must be 'N' or 'U'"))
    _check_tri(B, lbi, A, lai, mi, ni; side_left=side_left)
    a = T(alpha)
    nt = _resolve_threads(ws, threads)
    tr = trc != 0
    cj = trc == 2
    return _tri_core!(
        ws, A, lai, B, lbi, mi, ni, a, side_left, upper_stored, tr, cj, unit, nt, true
    )
end

function trsm!(
    ws::Workspace{T},
    A::AbstractVector{T},
    lda::Integer,
    X::AbstractVector{T},
    ldx::Integer,
    m::Integer,
    n::Integer,
    alpha=one(T);
    side::Char='L',
    uplo::Char='L',
    transa::Char='N',
    diag::Char='N',
    threads::Integer=1,
) where {T}
    mi, ni = Int(m), Int(n)
    lai, lxi = Int(lda), Int(ldx)
    side_left = side == 'L' || side == 'l'
    (side_left || side == 'R' || side == 'r') ||
        throw(ArgumentError("side must be 'L' or 'R'"))
    upper_stored = uplo == 'U' || uplo == 'u'
    (uplo == 'L' || uplo == 'l' || upper_stored) ||
        throw(ArgumentError("uplo must be 'L' or 'U'"))
    trc = _trans_code(transa)
    unit = diag == 'U' || diag == 'u'
    (diag == 'N' || diag == 'n' || unit) || throw(ArgumentError("diag must be 'N' or 'U'"))
    _check_tri(X, lxi, A, lai, mi, ni; side_left=side_left)
    a = T(alpha)
    nt = _resolve_threads(ws, threads)
    tr = trc != 0
    cj = trc == 2
    return _tri_core!(
        ws, A, lai, X, lxi, mi, ni, a, side_left, upper_stored, tr, cj, unit, nt, false
    )
end

function trsm_lower!(
    ws::Workspace{T},
    L::AbstractVector{T},
    ldl::Integer,
    X::AbstractVector{T},
    ldx::Integer,
    n::Integer,
    nrhs::Integer,
    alpha=one(T);
    threads::Integer=1,
) where {T}
    return trsm!(
        ws,
        L,
        ldl,
        X,
        ldx,
        n,
        nrhs,
        alpha;
        side='L',
        uplo='L',
        transa='N',
        diag='N',
        threads=threads,
    )
end

function trsm_upper!(
    ws::Workspace{T},
    U::AbstractVector{T},
    ldu::Integer,
    X::AbstractVector{T},
    ldx::Integer,
    n::Integer,
    nrhs::Integer,
    alpha=one(T);
    threads::Integer=1,
) where {T}
    return trsm!(
        ws,
        U,
        ldu,
        X,
        ldx,
        n,
        nrhs,
        alpha;
        side='L',
        uplo='U',
        transa='N',
        diag='N',
        threads=threads,
    )
end

# Generic (non-packed) TRMM helper.
function _trmm_generic_direct!(
    ::Type{T},
    A::AbstractVector{T},
    lda::Int,
    B::AbstractVector{T},
    ldb::Int,
    m::Int,
    n::Int,
    alpha::T,
    side_left::Bool,
    upper::Bool,
    tr::Bool,
    cj::Bool,
    unit::Bool,
) where {T}
    @inbounds if alpha != one(T)
        for i in 0:(m - 1), j in 0:(n - 1)
            B[i * ldb + j + 1] *= alpha
        end
    end
    @inbounds if side_left
        if !upper
            for i in (m - 1):-1:0
                for c in 0:(n - 1)
                    s = zero(T)
                    for q in 0:i
                        t = _tri_elem_generic(A, lda, i, q, tr, cj, unit)
                        s = _fmac(t, B[q * ldb + c + 1], s)
                    end
                    B[i * ldb + c + 1] = s
                end
            end
        else
            for i in 0:(m - 1)
                for c in 0:(n - 1)
                    s = zero(T)
                    for q in i:(m - 1)
                        t = _tri_elem_generic(A, lda, i, q, tr, cj, unit)
                        s = _fmac(t, B[q * ldb + c + 1], s)
                    end
                    B[i * ldb + c + 1] = s
                end
            end
        end
    else
        if !upper
            for c in 0:(n - 1)
                for r in 0:(m - 1)
                    s = zero(T)
                    for q in c:(n - 1)
                        t = _tri_elem_generic(A, lda, q, c, tr, cj, unit)
                        s = _fmac(B[r * ldb + q + 1], t, s)
                    end
                    B[r * ldb + c + 1] = s
                end
            end
        else
            for c in (n - 1):-1:0
                for r in 0:(m - 1)
                    s = zero(T)
                    for q in 0:c
                        t = _tri_elem_generic(A, lda, q, c, tr, cj, unit)
                        s = _fmac(B[r * ldb + q + 1], t, s)
                    end
                    B[r * ldb + c + 1] = s
                end
            end
        end
    end
    return nothing
end

end # module JuliaBlas3
