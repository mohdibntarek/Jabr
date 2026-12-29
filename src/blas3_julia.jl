# Pure-Julia dense BLAS-3 kernels (zero external dependencies).
#
# Row-major flat buffers with explicit leading dimensions (`ld` in elements).
# Float32/Float64 (and ComplexF32/ComplexF64) use packed Goto/BLIS-style
# blocking and register-shaped microkernels. Other scalar types (and strided
# buffers) use a generic scalar fallback with the same row-major API and no
# precision conversion.

module JuliaBlas3

export Workspace,
    gemm!, gemm_nn!, gemm_nt!, gemm_tn!, gemm_tt!,
    syrk!, syrk_lower!, syrk_upper!, syr2k!,
    herk!, her2k!, symm!, hemm!,
    trmm!, trsm!, trsm_lower!, trsm_upper!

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
const TRSM_LEAF = 64
const TRSM_REC_MIN = 1536
# Below this many multiply-adds, threaded calls run serially.
const _MIN_THREAD_WORK = 1 << 17

@inline _align_up(x::Int, a::Int) = cld(x, a) * a

@inline _is_real_simd(::Type{T}) where {T} = T === Float32 || T === Float64
@inline _is_complex_fast(::Type{T}) where {T} =
    T === Complex{Float32} || T === Complex{Float64}
@inline _use_simd(::Type{T}) where {T} = _is_real_simd(T)
@inline _use_packed(::Type{T}) where {T} = _is_real_simd(T) || _is_complex_fast(T)

@inline _mr(::Type{Float64}) = 4
@inline _mr(::Type{Float32}) = 6
@inline _mr(::Type{Complex{Float64}}) = 2
@inline _mr(::Type{Complex{Float32}}) = 2

@inline _vw(::Type{Float64}) = 4
@inline _vw(::Type{Float32}) = 8
@inline _rvw(::Type{Complex{Float64}}) = 4
@inline _rvw(::Type{Complex{Float32}}) = 8
@inline _nrv(::Type{Float64}) = 3
@inline _nrv(::Type{Float32}) = 2
@inline _nr(::Type{Float64}) = 12
@inline _nr(::Type{Float32}) = 16
@inline _nr(::Type{Complex{Float64}}) = 8
@inline _nr(::Type{Complex{Float32}}) = 16

@inline _kunroll(::Type{Float64}) = 8
@inline _kunroll(::Type{Float32}) = 4
@inline _kunroll(::Type{Complex{Float64}}) = 4
@inline _kunroll(::Type{Complex{Float32}}) = 4

@inline _kc(::Type{Float64}) = 1024
@inline _kc(::Type{Float32}) = 2048
@inline _kc(::Type{Complex{Float64}}) = 512
@inline _kc(::Type{Complex{Float32}}) = 1024
@inline _mc(::Type{Float64}) = 288
@inline _mc(::Type{Float32}) = 384
@inline _mc(::Type{Complex{Float64}}) = 144
@inline _mc(::Type{Complex{Float32}}) = 192
@inline _nc(::Type{Float64}) = 2304
@inline _nc(::Type{Float32}) = 2304
@inline _nc(::Type{Complex{Float64}}) = 1152
@inline _nc(::Type{Complex{Float32}}) = 1152

# Packing writes whole MR-row / NR-column groups, so the cache blocks must
# be multiples of the register tile (Zig checks the same at comptime).
for T in (Float32, Float64, ComplexF32, ComplexF64)
    _mc(T) % _mr(T) == 0 || error("blocking: _mc($T) must be a multiple of _mr($T)")
    _nc(T) % _nr(T) == 0 || error("blocking: _nc($T) must be a multiple of _nr($T)")
end

@inline _kcp(::Type{T}) where {T} =
    _align_up(_kc(T), _kunroll(T))
# Packed-B columns: a GEMM's NC panel plus per-worker NR padding, or one
# NB_TRSM-wide slot per right-side triangular worker, whichever is larger.
@inline _b_need(::Type{T}, mt::Int) where {T} =
    Base.checked_mul(_kcp(T), max(_nc(T) + 2 * mt * _nr(T),
                                  Base.checked_mul(mt, _tri_segcols(T))))
@inline _tri_segcols(::Type{T}) where {T} = _align_up(NB_TRSM, _nr(T))

@inline _real_type(::Type{T}) where {T} = real(T)

@inline _padd(p::Ptr{T}, n::Integer) where {T} = p + n * sizeof(T)

@inline _vload(::Val{N}, p::Ptr{T}) where {N,T} = unsafe_load(Ptr{NTuple{N,T}}(p))
@inline function _vstore!(::Val{N}, p::Ptr{T}, v::NTuple{N,T}) where {N,T}
    unsafe_store!(Ptr{NTuple{N,T}}(p), v)
    return nothing
end
@inline _vzero(::Val{N}, ::Type{T}) where {N,T} = ntuple(_ -> zero(T), Val(N))
@inline _vadd(a::NTuple{N,T}, b::NTuple{N,T}) where {N,T} =
    ntuple(i -> a[i] + b[i], Val(N))
# Multiply-add with a fixed rounding: fused when the CPU has FMA, otherwise
# unfused. `muladd` lets LLVM decide per call site, so full SIMD tiles, edge
# tiles and scalar tails could round differently, making results depend on
# how work is split across threads.
@inline _fmac(a::T, b::T, c::T) where {T<:Union{Float32,Float64}} =
    Core.Intrinsics.have_fma(T) ? fma(a, b, c) : a * b + c
@inline function _fmac(a::Complex{T}, b::Complex{T}, c::Complex{T}) where {T<:Union{Float32,Float64}}
    ar, ai, br, bi = reim(a)..., reim(b)...
    return Complex(_fmac(-ai, bi, _fmac(ar, br, real(c))),
                   _fmac(ai, br, _fmac(ar, bi, imag(c))))
end
@inline _fmac(a, b, c) = muladd(a, b, c)

@inline _vmuladd(a::T, v::NTuple{N,T}, c::NTuple{N,T}) where {N,T} =
    ntuple(i -> _fmac(a, v[i], c[i]), Val(N))
@inline _vsub(a::NTuple{N,T}, b::NTuple{N,T}) where {N,T} =
    ntuple(i -> a[i] - b[i], Val(N))
@inline _vscale(a::T, v::NTuple{N,T}) where {N,T} =
    ntuple(i -> a * v[i], Val(N))
@inline _vdiv(v::NTuple{N,T}, d::T) where {N,T} =
    ntuple(i -> v[i] / d, Val(N))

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
@inline _unit_stride(x::AbstractVector) = false

@inline _threadsafe_writes(C::AbstractVector) = C isa StridedArray
@inline _use_packed(::Type{T}, xs::AbstractVector...) where {T} =
    _use_packed(T) && all(_unit_stride, xs)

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

    function Workspace{T}(a::Vector{T}, b::Vector{T}, max_threads::Integer) where {T}
        mt = Int(max_threads)
        mt >= 1 || throw(ArgumentError("max_threads must be >= 1"))
        if _use_packed(T)
            aneed = try
                Base.checked_mul(mt, Base.checked_mul(_mc(T), _kcp(T)))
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
            _overlap(a, b) && throw(ArgumentError("workspace A and B buffers must not overlap"))
        end
        return new{T}(a, b, mt)
    end
end

"""
    Workspace(T, max_threads=1)

Reusable packing buffers for kernels on element type `T`, sized for calls with
up to `max_threads` threads. For `Float32`/`Float64`/`ComplexF32`/`ComplexF64`
this allocates one packed-A block per thread (`_mc(T) * _kc(T)` elements,
about 2.4 MB for `Float64`) plus a shared packed-B buffer of
`_kcp(T) * max(_nc(T) + 2 * max_threads * _nr(T), max_threads * _tri_segcols(T))`
elements (about 19 MB for `Float64`), so create it once and reuse it. Generic element types allocate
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
        need_a = nt * _mc(T) * _kcp(T)
        need_b = _b_need(T, ws.max_threads)
        (length(ws.a) >= need_a && length(ws.b) >= need_b) ||
            throw(ArgumentError("workspace buffers were resized below their required size"))
    end
    return nt
end

# ---------------------------------------------------------------------------
# Dimension checks
# ---------------------------------------------------------------------------

@inline function _fits(buf, rows::Int, ld::Int, cols::Int)
    need, o1 = Base.mul_with_overflow(rows - 1, ld)
    need, o2 = Base.add_with_overflow(need, cols)
    return !(o1 | o2) && length(buf) >= need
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
    lda >= max(adim, 1) || throw(DimensionMismatch("lda must be >= $(side_left ? "m" : "n")"))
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
    lda >= max(adim, 1) || throw(DimensionMismatch("lda must be >= $(side_left ? "m" : "n")"))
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
    ::Type{T}, ap::Ptr{T}, a::Ptr{T}, lda::Int,
    ic::Int, mc::Int, pc::Int, kc::Int, alpha::T, kcp::Int,
    trans::Bool, conjf::Bool,
) where {T}
    MRv = _mr(T)
    ir = 0
    while ir < mc
        rows = min(MRv, mc - ir)
        base = (ir ÷ MRv) * MRv * kcp
        for i in 0:(MRv - 1)
            dst = _padd(ap, base + i * kcp)
            if i < rows
                if !trans
                    src = _padd(a, (ic + ir + i) * lda + pc)
                    if !conjf
                        if alpha == one(T)
                            for kk in 0:(kc - 1)
                                unsafe_store!(dst, unsafe_load(src, kk + 1), kk + 1)
                            end
                        else
                            for kk in 0:(kc - 1)
                                unsafe_store!(dst, alpha * unsafe_load(src, kk + 1), kk + 1)
                            end
                        end
                    else
                        if alpha == one(T)
                            for kk in 0:(kc - 1)
                                unsafe_store!(dst, _cj(unsafe_load(src, kk + 1)), kk + 1)
                            end
                        else
                            for kk in 0:(kc - 1)
                                unsafe_store!(dst, alpha * _cj(unsafe_load(src, kk + 1)), kk + 1)
                            end
                        end
                    end
                else
                    # stored is transposed: logical (row, k) = stored (k, row)
                    if !conjf
                        if alpha == one(T)
                            for kk in 0:(kc - 1)
                                v = unsafe_load(_padd(a, (pc + kk) * lda + ic + ir + i))
                                unsafe_store!(dst, v, kk + 1)
                            end
                        else
                            for kk in 0:(kc - 1)
                                v = unsafe_load(_padd(a, (pc + kk) * lda + ic + ir + i))
                                unsafe_store!(dst, alpha * v, kk + 1)
                            end
                        end
                    else
                        if alpha == one(T)
                            for kk in 0:(kc - 1)
                                v = _cj(unsafe_load(_padd(a, (pc + kk) * lda + ic + ir + i)))
                                unsafe_store!(dst, v, kk + 1)
                            end
                        else
                            for kk in 0:(kc - 1)
                                v = _cj(unsafe_load(_padd(a, (pc + kk) * lda + ic + ir + i)))
                                unsafe_store!(dst, alpha * v, kk + 1)
                            end
                        end
                    end
                end
                if kc < kcp
                    for kk in kc:(kcp - 1)
                        unsafe_store!(dst, zero(T), kk + 1)
                    end
                end
            end
        end
        ir += MRv
    end
    return nothing
end

@inline function _sym_read(
    ::Type{T}, a::Ptr{T}, lda::Int, i::Int, j::Int, upper::Bool, herm::Bool,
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

@inline function _pack_a_sym!(
    ::Type{T}, ap::Ptr{T}, a::Ptr{T}, lda::Int,
    ic::Int, mc::Int, pc::Int, kc::Int, alpha::T, kcp::Int,
    upper::Bool, herm::Bool,
) where {T}
    MRv = _mr(T)
    ir = 0
    while ir < mc
        rows = min(MRv, mc - ir)
        base = (ir ÷ MRv) * MRv * kcp
        for i in 0:(MRv - 1)
            dst = _padd(ap, base + i * kcp)
            if i < rows
                gi = ic + ir + i
                if alpha == one(T)
                    for kk in 0:(kc - 1)
                        v = _sym_read(T, a, lda, gi, pc + kk, upper, herm)
                        unsafe_store!(dst, v, kk + 1)
                    end
                else
                    for kk in 0:(kc - 1)
                        v = _sym_read(T, a, lda, gi, pc + kk, upper, herm)
                        unsafe_store!(dst, alpha * v, kk + 1)
                    end
                end
                if kc < kcp
                    for kk in kc:(kcp - 1)
                        unsafe_store!(dst, zero(T), kk + 1)
                    end
                end
            end
        end
        ir += MRv
    end
    return nothing
end

@inline function _pack_b_general!(
    ::Type{T}, bp::Ptr{T}, b::Ptr{T}, ldb::Int,
    pc::Int, kc::Int, jc::Int, nj::Int, kcp::Int,
    trans::Bool, conjf::Bool,
) where {T}
    NRv = _nr(T)
    jr = 0
    while jr < nj
        base = (jr ÷ NRv) * kcp * NRv
        if !trans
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

@inline function _pack_b_sym!(
    ::Type{T}, bp::Ptr{T}, a::Ptr{T}, lda::Int,
    pc::Int, kc::Int, jc::Int, nj::Int, kcp::Int,
    upper::Bool, herm::Bool,
) where {T}
    NRv = _nr(T)
    jr = 0
    while jr < nj
        base = (jr ÷ NRv) * kcp * NRv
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
    ap::Ptr{Float64}, bp::Ptr{Float64}, c::Ptr{Float64}, ldc::Int, kcp::Int,
)
    VW = 4
    NR = 12
    z = _vzero(Val(VW), Float64)
    c00 = z; c01 = z; c02 = z
    c10 = z; c11 = z; c12 = z
    c20 = z; c21 = z; c22 = z
    c30 = z; c31 = z; c32 = z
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
            c00 = _vmuladd(a0, b0, c00); c01 = _vmuladd(a0, b1, c01); c02 = _vmuladd(a0, b2, c02)
            c10 = _vmuladd(a1, b0, c10); c11 = _vmuladd(a1, b1, c11); c12 = _vmuladd(a1, b2, c12)
            c20 = _vmuladd(a2, b0, c20); c21 = _vmuladd(a2, b1, c21); c22 = _vmuladd(a2, b2, c22)
            c30 = _vmuladd(a3, b0, c30); c31 = _vmuladd(a3, b1, c31); c32 = _vmuladd(a3, b2, c32)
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
        c00 = _vmuladd(a0, b0, c00); c01 = _vmuladd(a0, b1, c01); c02 = _vmuladd(a0, b2, c02)
        c10 = _vmuladd(a1, b0, c10); c11 = _vmuladd(a1, b1, c11); c12 = _vmuladd(a1, b2, c12)
        c20 = _vmuladd(a2, b0, c20); c21 = _vmuladd(a2, b1, c21); c22 = _vmuladd(a2, b2, c22)
        c30 = _vmuladd(a3, b0, c30); c31 = _vmuladd(a3, b1, c31); c32 = _vmuladd(a3, b2, c32)
        k += 1
    end
    for (i, row) in enumerate((
        (c00, c01, c02), (c10, c11, c12),
        (c20, c21, c22), (c30, c31, c32),
    ))
        base = _padd(c, (i - 1) * ldc)
        _vstore!(Val(VW), _padd(base, 0), _vadd(_vload(Val(VW), _padd(base, 0)), row[1]))
        _vstore!(Val(VW), _padd(base, VW), _vadd(_vload(Val(VW), _padd(base, VW)), row[2]))
        _vstore!(Val(VW), _padd(base, 2 * VW), _vadd(_vload(Val(VW), _padd(base, 2 * VW)), row[3]))
    end
    return nothing
end

@inline function _ukernel_f32_full!(
    ap::Ptr{Float32}, bp::Ptr{Float32}, c::Ptr{Float32}, ldc::Int, kcp::Int,
)
    VW = 8
    NR = 16
    z = _vzero(Val(VW), Float32)
    c00 = z; c01 = z
    c10 = z; c11 = z
    c20 = z; c21 = z
    c30 = z; c31 = z
    c40 = z; c41 = z
    c50 = z; c51 = z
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
            c00 = _vmuladd(a0, b0, c00); c01 = _vmuladd(a0, b1, c01)
            c10 = _vmuladd(a1, b0, c10); c11 = _vmuladd(a1, b1, c11)
            c20 = _vmuladd(a2, b0, c20); c21 = _vmuladd(a2, b1, c21)
            c30 = _vmuladd(a3, b0, c30); c31 = _vmuladd(a3, b1, c31)
            c40 = _vmuladd(a4, b0, c40); c41 = _vmuladd(a4, b1, c41)
            c50 = _vmuladd(a5, b0, c50); c51 = _vmuladd(a5, b1, c51)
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
        c00 = _vmuladd(a0, b0, c00); c01 = _vmuladd(a0, b1, c01)
        c10 = _vmuladd(a1, b0, c10); c11 = _vmuladd(a1, b1, c11)
        c20 = _vmuladd(a2, b0, c20); c21 = _vmuladd(a2, b1, c21)
        c30 = _vmuladd(a3, b0, c30); c31 = _vmuladd(a3, b1, c31)
        c40 = _vmuladd(a4, b0, c40); c41 = _vmuladd(a4, b1, c41)
        c50 = _vmuladd(a5, b0, c50); c51 = _vmuladd(a5, b1, c51)
        k += 1
    end
    for (i, row) in enumerate((
        (c00, c01), (c10, c11), (c20, c21),
        (c30, c31), (c40, c41), (c50, c51),
    ))
        base = _padd(c, (i - 1) * ldc)
        _vstore!(Val(VW), _padd(base, 0), _vadd(_vload(Val(VW), _padd(base, 0)), row[1]))
        _vstore!(Val(VW), _padd(base, VW), _vadd(_vload(Val(VW), _padd(base, VW)), row[2]))
    end
    return nothing
end

@inline function _ukernel_full!(
    ::Type{T}, ap::Ptr{T}, bp::Ptr{T}, c::Ptr{T}, ldc::Int, kcp::Int,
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
    ::Type{T}, ap::Ptr{T}, bp::Ptr{T}, c::Ptr{T}, ldc::Int, kcp::Int,
    rows::Int, cols::Int, row_base::Int, col_base::Int, mode::Int,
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

@inline function _store_cplx_row!(
    ::Type{T}, crow::Ptr{T}, re::NTuple{VW,R}, im::NTuple{VW,R}, col_off::Int,
) where {T,R,VW}
    for lane in 0:(VW - 1)
        p = _padd(crow, col_off + lane)
        old = unsafe_load(p)
        unsafe_store!(p, T(real(old) + re[lane + 1], imag(old) + im[lane + 1]))
    end
    return nothing
end

@inline function _ukernel_cplx_full!(
    ::Type{T}, apR::Ptr{R}, bpR::Ptr{R}, c::Ptr{T}, ldc::Int, kcp::Int,
) where {T,R}
    VW = _rvw(T)
    NR = 2 * VW
    MR = 2
    z = _vzero(Val(VW), R)
    cr00 = z; ci00 = z; cr01 = z; ci01 = z
    cr10 = z; ci10 = z; cr11 = z; ci11 = z
    k = 0
    ku = _kunroll(T)
    while k + ku <= kcp
        for _ in 0:(ku - 1)
            br0 = _vload(Val(VW), _padd(bpR, k * NR))
            br1 = _vload(Val(VW), _padd(bpR, k * NR + VW))
            bi0 = _vload(Val(VW), _padd(bpR, kcp * NR + k * NR))
            bi1 = _vload(Val(VW), _padd(bpR, kcp * NR + k * NR + VW))
            ar0 = unsafe_load(_padd(apR, k))
            ai0 = unsafe_load(_padd(apR, MR * kcp + k))
            ar1 = unsafe_load(_padd(apR, kcp + k))
            ai1 = unsafe_load(_padd(apR, MR * kcp + kcp + k))
            cr00 = _vmuladd(-ai0, bi0, _vmuladd(ar0, br0, cr00))
            ci00 = _vmuladd(ai0, br0, _vmuladd(ar0, bi0, ci00))
            cr01 = _vmuladd(-ai0, bi1, _vmuladd(ar0, br1, cr01))
            ci01 = _vmuladd(ai0, br1, _vmuladd(ar0, bi1, ci01))
            cr10 = _vmuladd(-ai1, bi0, _vmuladd(ar1, br0, cr10))
            ci10 = _vmuladd(ai1, br0, _vmuladd(ar1, bi0, ci10))
            cr11 = _vmuladd(-ai1, bi1, _vmuladd(ar1, br1, cr11))
            ci11 = _vmuladd(ai1, br1, _vmuladd(ar1, bi1, ci11))
            k += 1
        end
    end
    while k < kcp
        br0 = _vload(Val(VW), _padd(bpR, k * NR))
        br1 = _vload(Val(VW), _padd(bpR, k * NR + VW))
        bi0 = _vload(Val(VW), _padd(bpR, kcp * NR + k * NR))
        bi1 = _vload(Val(VW), _padd(bpR, kcp * NR + k * NR + VW))
        ar0 = unsafe_load(_padd(apR, k))
        ai0 = unsafe_load(_padd(apR, MR * kcp + k))
        ar1 = unsafe_load(_padd(apR, kcp + k))
        ai1 = unsafe_load(_padd(apR, MR * kcp + kcp + k))
        cr00 = _vmuladd(-ai0, bi0, _vmuladd(ar0, br0, cr00))
        ci00 = _vmuladd(ai0, br0, _vmuladd(ar0, bi0, ci00))
        cr01 = _vmuladd(-ai0, bi1, _vmuladd(ar0, br1, cr01))
        ci01 = _vmuladd(ai0, br1, _vmuladd(ar0, bi1, ci01))
        cr10 = _vmuladd(-ai1, bi0, _vmuladd(ar1, br0, cr10))
        ci10 = _vmuladd(ai1, br0, _vmuladd(ar1, bi0, ci10))
        cr11 = _vmuladd(-ai1, bi1, _vmuladd(ar1, br1, cr11))
        ci11 = _vmuladd(ai1, br1, _vmuladd(ar1, bi1, ci11))
        k += 1
    end
    row0 = c
    row1 = _padd(c, ldc)
    _store_cplx_row!(T, row0, cr00, ci00, 0)
    _store_cplx_row!(T, row0, cr01, ci01, VW)
    _store_cplx_row!(T, row1, cr10, ci10, 0)
    _store_cplx_row!(T, row1, cr11, ci11, VW)
    return nothing
end

@inline function _ukernel_cplx_partial!(
    ::Type{T}, apR::Ptr{R}, bpR::Ptr{R}, c::Ptr{T}, ldc::Int, kcp::Int,
    rows::Int, cols::Int, row_base::Int, col_base::Int, mode::Int,
) where {T,R}
    NRv = _nr(T)
    MRv = _mr(T)
    for i in 0:(rows - 1)
        gi = row_base + i
        crow = _padd(c, i * ldc)
        arow_r = _padd(apR, i * kcp)
        arow_i = _padd(apR, MRv * kcp + i * kcp)
        for j in 0:(cols - 1)
            gj = col_base + j
            if (mode == 1 && gi < gj) || (mode == 2 && gi > gj)
                continue
            end
            sr = zero(R); si = zero(R)
            for k in 0:(kcp - 1)
                ar = unsafe_load(_padd(arow_r, k))
                ai = unsafe_load(_padd(arow_i, k))
                br = unsafe_load(_padd(bpR, k * NRv + j))
                bi = unsafe_load(_padd(bpR, kcp * NRv + k * NRv + j))
                # Same operation order as the vector microkernel so edge
                # tiles round identically (results independent of strips).
                sr = _fmac(-ai, bi, _fmac(ar, br, sr))
                si = _fmac(ai, br, _fmac(ar, bi, si))
            end
            old = unsafe_load(crow, j + 1)
            unsafe_store!(crow, T(real(old) + sr, imag(old) + si), j + 1)
        end
    end
    return nothing
end

@inline function _pack_a_cplx!(
    ::Type{T}, apR::Ptr{R}, a::Ptr{T}, lda::Int, ic::Int, mc::Int,
    pc::Int, kc::Int, alpha::T, kcp::Int, asym::Bool, aherm::Bool,
    atr::Bool, acj::Bool, upper::Bool,
) where {T,R}
    MRv = _mr(T)
    ir = 0
    while ir < mc
        rows = min(MRv, mc - ir)
        panel = _padd(apR, ((ir ÷ MRv) * MRv * kcp) * 2)
        for i in 0:(rows - 1)
            rrow = _padd(panel, i * kcp)
            irow = _padd(panel, MRv * kcp + i * kcp)
            gi = ic + ir + i
            for k in 0:(kc - 1)
                gk = pc + k
                v = if asym
                    _sym_read(T, a, lda, gi, gk, upper, aherm)
                else
                    raw = if !atr
                        unsafe_load(_padd(a, gi * lda + gk))
                    else
                        unsafe_load(_padd(a, gk * lda + gi))
                    end
                    acj ? _cj(raw) : raw
                end
                if alpha != one(T)
                    v = alpha * v
                end
                unsafe_store!(rrow, real(v), k + 1)
                unsafe_store!(irow, imag(v), k + 1)
            end
            for k in kc:(kcp - 1)
                unsafe_store!(rrow, zero(R), k + 1)
                unsafe_store!(irow, zero(R), k + 1)
            end
        end
        ir += MRv
    end
    return nothing
end

@inline function _pack_b_cplx!(
    ::Type{T}, bpR::Ptr{R}, b::Ptr{T}, ldb::Int, pc::Int, kc::Int,
    jc::Int, nj::Int, kcp::Int, bsym::Bool, bherm::Bool,
    btr::Bool, bcj::Bool, upper::Bool,
) where {T,R}
    NRv = _nr(T)
    jr = 0
    while jr < nj
        panel = _padd(bpR, ((jr ÷ NRv) * NRv * kcp) * 2)
        for k in 0:(kc - 1)
            rrow = _padd(panel, k * NRv)
            irow = _padd(panel, kcp * NRv + k * NRv)
            for c in 0:(NRv - 1)
                if jr + c < nj
                    gk = pc + k
                    gj = jc + jr + c
                    v = if bsym
                        _sym_read(T, b, ldb, gk, gj, upper, bherm)
                    else
                        raw = if !btr
                            unsafe_load(_padd(b, gk * ldb + gj))
                        else
                            unsafe_load(_padd(b, gj * ldb + gk))
                        end
                        bcj ? _cj(raw) : raw
                    end
                    unsafe_store!(rrow, real(v), c + 1)
                    unsafe_store!(irow, imag(v), c + 1)
                else
                    unsafe_store!(rrow, zero(R), c + 1)
                    unsafe_store!(irow, zero(R), c + 1)
                end
            end
        end
        for k in kc:(kcp - 1)
            rrow = _padd(panel, k * NRv)
            irow = _padd(panel, kcp * NRv + k * NRv)
            for c in 0:(NRv - 1)
                unsafe_store!(rrow, zero(R), c + 1)
                unsafe_store!(irow, zero(R), c + 1)
            end
        end
        jr += NRv
    end
    return nothing
end

function _gemm_strip_worker_cplx!(
    ::Type{T}, ctx::_GemmCtx{T}, worker::Int, nworkers::Int,
) where {T}
    R = _real_type(T)
    MCv = _mc(T); NCv = _nc(T); MRv = _mr(T); NRv = _nr(T)
    KCv = _kc(T); KCPT = _kcp(T); ku = _kunroll(T)
    aprC = _padd(ctx.ap, worker * MCv * KCPT)
    aprR = _as_realptr(R, aprC)
    bstride = _align_up(cld(NCv, nworkers), NRv)
    jc = 0
    while jc < ctx.n
        nj = min(NCv, ctx.n - jc)
        sc0, sc1 = _strip_range(ctx, jc, nj, worker, nworkers, NRv)
        # Balanced triangular strips can exceed the fixed slot: process them
        # in slot-wide sub-strips.
        for c0 in sc0:bstride:(sc1 - 1)
            c1 = min(sc1, c0 + bstride)
            wnj = c1 - c0
            bprC = _padd(ctx.bp, worker * KCPT * bstride)
            bprR = _as_realptr(R, bprC)
            pc = 0
            while pc < ctx.k
                kc = min(KCv, ctx.k - pc)
                kcp = _align_up(kc, ku)
                _pack_b_cplx!(T, bprR, ctx.b, ctx.ldb, pc, kc, jc + c0, wnj, kcp,
                              ctx.bsym, ctx.bherm, ctx.btr, ctx.bcj, ctx.upper)
                ic = if ctx.mode == 0
                    0
                elseif ctx.mode == 1
                    ((jc + c0) ÷ MCv) * MCv
                else
                    0
                end
                while ic < ctx.m
                    if ctx.mode == 2 && ic >= jc + c1
                        break
                    end
                    mc = min(MCv, ctx.m - ic)
                    _pack_a_cplx!(T, aprR, ctx.a, ctx.lda, ic, mc, pc, kc,
                                  ctx.alpha, kcp, ctx.asym, ctx.aherm,
                                  ctx.atr, ctx.acj, ctx.upper)
                    ir = 0
                    while ir < mc
                        rows = min(MRv, mc - ir)
                        gi = ic + ir
                        apanel = _padd(aprR, ir * kcp * 2)
                        jr = 0
                        while jr < wnj
                            cols = min(NRv, wnj - jr)
                            gj = jc + c0 + jr
                            bpanel = _padd(bprR, jr * kcp * 2)
                            cptr = _padd(ctx.c, gi * ctx.ldc + gj)
                            if ctx.mode == 0
                                if rows == MRv && cols == NRv
                                    _ukernel_cplx_full!(T, apanel, bpanel, cptr, ctx.ldc, kcp)
                                else
                                    _ukernel_cplx_partial!(T, apanel, bpanel, cptr, ctx.ldc,
                                        kcp, rows, cols, gi, gj, 0)
                                end
                            elseif ctx.mode == 1
                                if gi + rows > gj
                                    full = gi >= gj + cols - 1
                                    if full && rows == MRv && cols == NRv
                                        _ukernel_cplx_full!(T, apanel, bpanel, cptr, ctx.ldc, kcp)
                                    elseif full
                                        _ukernel_cplx_partial!(T, apanel, bpanel, cptr, ctx.ldc,
                                            kcp, rows, cols, gi, gj, 0)
                                    else
                                        _ukernel_cplx_partial!(T, apanel, bpanel, cptr, ctx.ldc,
                                            kcp, rows, cols, gi, gj, 1)
                                    end
                                end
                            else
                                if gi < gj + cols
                                    full = gi + rows - 1 <= gj
                                    if full && rows == MRv && cols == NRv
                                        _ukernel_cplx_full!(T, apanel, bpanel, cptr, ctx.ldc, kcp)
                                    elseif full
                                        _ukernel_cplx_partial!(T, apanel, bpanel, cptr, ctx.ldc,
                                            kcp, rows, cols, gi, gj, 0)
                                    else
                                        _ukernel_cplx_partial!(T, apanel, bpanel, cptr, ctx.ldc,
                                            kcp, rows, cols, gi, gj, 2)
                                    end
                                end
                            end
                            jr += NRv
                        end
                        ir += MRv
                    end
                    ic += MCv
                end
                pc += KCv
            end
        end
        jc += NCv
    end
    return nothing
end

# Columns [c0, c1) of the NC panel at `jc` owned by `worker`. Full GEMM uses
# equal NR-aligned strips. Triangular stores (SYRK/HERK/..., mode 1 lower /
# 2 upper) do uneven work per column (m - j or j + 1 rows), so their
# NR-aligned strips are sized for equal work instead. Packed-B slots stay per
# worker (worker * KCPT * bstride): workers move through the NC panels
# unsynchronized, so slots must not depend on the panel.
function _strip_range(ctx::_GemmCtx, jc::Int, nj::Int, worker::Int, nworkers::Int, NRv::Int)
    if ctx.mode == 0 || nworkers == 1
        sw = _align_up(cld(nj, nworkers), NRv)
        c0 = min(nj, worker * sw)
        return c0, min(nj, c0 + sw)
    end
    return _tri_bound(ctx, jc, nj, worker, nworkers, NRv),
           _tri_bound(ctx, jc, nj, worker + 1, nworkers, NRv)
end

@inline _col_work(ctx::_GemmCtx, col::Int) =
    Int128(ctx.mode == 1 ? max(ctx.m - col, 0) : min(col + 1, ctx.m))

# Smallest NR-aligned column c (or nj) whose panel prefix holds at least
# t/nworkers of the panel's triangular work.
function _tri_bound(ctx::_GemmCtx, jc::Int, nj::Int, t::Int, nworkers::Int, NRv::Int)
    t == 0 && return 0
    t >= nworkers && return nj
    total = zero(Int128)
    for j in 0:(nj - 1)
        total += _col_work(ctx, jc + j)
    end
    acc = zero(Int128)
    c = 0
    while c < nj
        acc * nworkers >= total * t && return c
        for j in c:(min(c + NRv, nj) - 1)
            acc += _col_work(ctx, jc + j)
        end
        c += NRv
    end
    return nj
end

function _gemm_strip_worker!(::Type{T}, ctx::_GemmCtx{T}, worker::Int, nworkers::Int) where {T}
    if _is_complex_fast(T)
        _gemm_strip_worker_cplx!(T, ctx, worker, nworkers)
        return nothing
    end
    MCv = _mc(T)
    NCv = _nc(T)
    MRv = _mr(T)
    NRv = _nr(T)
    KCv = _kc(T)
    KCPT = _kcp(T)
    ku = _kunroll(T)
    bstride = _align_up(cld(NCv, nworkers), NRv)
    jc = 0
    while jc < ctx.n
        nj = min(NCv, ctx.n - jc)
        sc0, sc1 = _strip_range(ctx, jc, nj, worker, nworkers, NRv)
        # Balanced triangular strips can exceed the fixed slot: process them
        # in slot-wide sub-strips.
        for c0 in sc0:bstride:(sc1 - 1)
            c1 = min(sc1, c0 + bstride)
            wnj = c1 - c0
            bpw = _padd(ctx.bp, worker * KCPT * bstride)
            apr = _padd(ctx.ap, worker * MCv * KCPT)
            pc = 0
            while pc < ctx.k
                kc = min(KCv, ctx.k - pc)
                kcp = _align_up(kc, ku)
                if ctx.bsym
                    _pack_b_sym!(T, bpw, ctx.b, ctx.ldb, pc, kc, jc + c0, wnj, kcp,
                                 ctx.upper, ctx.bherm)
                else
                    _pack_b_general!(T, bpw, ctx.b, ctx.ldb, pc, kc, jc + c0, wnj, kcp,
                                     ctx.btr, ctx.bcj)
                end
                if ctx.mode == 0
                    ic = 0
                elseif ctx.mode == 1
                    ic = ((jc + c0) ÷ MCv) * MCv
                else
                    ic = 0
                end
                while ic < ctx.m
                    if ctx.mode == 2 && ic >= jc + c1
                        break
                    end
                    mc = min(MCv, ctx.m - ic)
                    if ctx.asym
                        _pack_a_sym!(T, apr, ctx.a, ctx.lda, ic, mc, pc, kc,
                                     ctx.alpha, kcp, ctx.upper, ctx.aherm)
                    else
                        _pack_a_general!(T, apr, ctx.a, ctx.lda, ic, mc, pc, kc,
                                         ctx.alpha, kcp, ctx.atr, ctx.acj)
                    end
                    ir = 0
                    while ir < mc
                        rows = min(MRv, mc - ir)
                        gi = ic + ir
                        apptr = _padd(apr, ir * kcp)
                        jr = 0
                        while jr < wnj
                            cols = min(NRv, wnj - jr)
                            gj = jc + c0 + jr
                            bpptr = _padd(bpw, jr * kcp)
                            cptr = _padd(ctx.c, gi * ctx.ldc + gj)
                            if ctx.mode == 0
                                if rows == MRv && cols == NRv && _use_simd(T)
                                    _ukernel_full!(T, apptr, bpptr, cptr, ctx.ldc, kcp)
                                else
                                    _ukernel_packed_generic!(T, apptr, bpptr, cptr,
                                        ctx.ldc, kcp, rows, cols, gi, gj, 0)
                                end
                            elseif ctx.mode == 1
                                if gi + rows <= gj
                                    # tile strictly above the lower triangle
                                else
                                    full = gi >= gj + cols - 1
                                    if full && rows == MRv && cols == NRv && _use_simd(T)
                                        _ukernel_full!(T, apptr, bpptr, cptr, ctx.ldc, kcp)
                                    elseif full
                                        _ukernel_packed_generic!(T, apptr, bpptr, cptr,
                                            ctx.ldc, kcp, rows, cols, gi, gj, 0)
                                    else
                                        _ukernel_packed_generic!(T, apptr, bpptr, cptr,
                                            ctx.ldc, kcp, rows, cols, gi, gj, 1)
                                    end
                                end
                            else
                                if gi >= gj + cols
                                    # tile strictly below the upper triangle
                                else
                                    full = gi + rows - 1 <= gj
                                    if full && rows == MRv && cols == NRv && _use_simd(T)
                                        _ukernel_full!(T, apptr, bpptr, cptr, ctx.ldc, kcp)
                                    elseif full
                                        _ukernel_packed_generic!(T, apptr, bpptr, cptr,
                                            ctx.ldc, kcp, rows, cols, gi, gj, 0)
                                    else
                                        _ukernel_packed_generic!(T, apptr, bpptr, cptr,
                                            ctx.ldc, kcp, rows, cols, gi, gj, 2)
                                    end
                                end
                            end
                            jr += NRv
                        end
                        ir += MRv
                    end
                    ic += MCv
                end
                pc += KCv
            end
        end
        jc += NCv
    end
    return nothing
end

function _gemm_packed_core!(ctx::_GemmCtx{T}, nt::Int) where {T}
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
    nw = min(nt, max(1, cld(n, _nr(T))))
    if nw < nt && _gemm_row_split!(ctx, nt)
        return nothing
    end
    if nw <= 1
        _gemm_strip_worker!(T, ctx, 0, 1)
    else
        @sync for t in 0:(nw - 1)
            Threads.@spawn _gemm_strip_worker!(T, ctx, t, nw)
        end
    end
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
    rows = _align_up(cld(ctx.m, want), MRv)
    nw = cld(ctx.m, rows)
    slot = _align_up(min(ctx.n, _nc(T)), NRv)
    # The packed-B buffer holds at least NC + 2*nt*NR columns (see _b_need).
    (nw >= 2 && nw * slot <= _nc(T) + 2 * nt * NRv) || return false
    KCPT = _kcp(T); MCv = _mc(T)
    @sync for t in 0:(nw - 1)
        r0 = t * rows
        mt = min(rows, ctx.m - r0)
        sub = _GemmCtx{T}(
            _padd(ctx.c, r0 * ctx.ldc), ctx.ldc,
            ctx.atr ? _padd(ctx.a, r0) : _padd(ctx.a, r0 * ctx.lda), ctx.lda,
            ctx.atr, ctx.acj, ctx.asym, ctx.aherm,
            ctx.b, ctx.ldb, ctx.btr, ctx.bcj, ctx.bsym, ctx.bherm,
            mt, ctx.n, ctx.k, ctx.alpha, ctx.mode, ctx.upper,
            _padd(ctx.ap, t * MCv * KCPT), _padd(ctx.bp, t * KCPT * slot),
        )
        Threads.@spawn _gemm_strip_worker!(T, sub, 0, 1)
    end
    return true
end

@inline function _trans_flags(tr::Int)
    return (tr != 0, tr == 2)
end

# Internal add-only rectangular GEMM used by TRMM/TRSM updates.
function _gemm_update!(
    ::Type{T}, C::Ptr{T}, ldc::Int, A::Ptr{T}, lda::Int,
    atr::Bool, acj::Bool, B::Ptr{T}, ldb::Int, btr::Bool, bcj::Bool,
    m::Int, n::Int, k::Int, alpha::T,
    ap::Ptr{T}, bp::Ptr{T}, nt::Int, bcols::Int=_nc(T),
) where {T}
    # `bp` only holds `bcols` packed columns (a per-task slot when the caller
    # is a threaded triangular worker), so update in column chunks that fit.
    step = min(_nc(T), bcols)
    j = 0
    while j < n
        nj = min(step, n - j)
        Bj = btr ? _padd(B, j * ldb) : _padd(B, j)
        ctx = _GemmCtx{T}(
            _padd(C, j), ldc, A, lda, atr, acj, false, false, Bj, ldb, btr, bcj,
            false, false, m, nj, k, alpha, 0, false, ap, bp,
        )
        _gemm_packed_core!(ctx, nt)
        j += nj
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Generic scalar fallbacks
# ---------------------------------------------------------------------------

@inline function _read_logical(A::AbstractVector, ld::Int, tr::Bool, cj::Bool, i::Int, q::Int)
    v = tr ? A[q * ld + i + 1] : A[i * ld + q + 1]
    return cj ? _cj(v) : v
end

function _gemm_generic_rows!(
    ::Type{T}, C::AbstractVector{T}, ldc::Int, A::AbstractVector{T}, lda::Int,
    B::AbstractVector{T}, ldb::Int, m::Int, n::Int, k::Int, alpha::T, beta::T,
    atr::Bool, acj::Bool, btr::Bool, bcj::Bool, worker::Int, nworkers::Int,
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
    ::Type{T}, C::AbstractVector{T}, ldc::Int, A::AbstractVector{T}, lda::Int,
    B::AbstractVector{T}, ldb::Int, m::Int, n::Int, k::Int, alpha::T, beta::T,
    atr::Bool, acj::Bool, btr::Bool, bcj::Bool, nt::Int,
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
        _gemm_generic_rows!(T, C, ldc, A, lda, B, ldb, m, n, k, alpha, beta,
                            atr, acj, btr, bcj, 0, 1)
    else
        @sync for t in 0:(nt - 1)
            Threads.@spawn _gemm_generic_rows!(
                T, C, ldc, A, lda, B, ldb, m, n, k, alpha, beta,
                atr, acj, btr, bcj, t, nt,
            )
        end
    end
    return nothing
end

@inline function _sym_read_generic(A::AbstractVector, ld::Int, i::Int, j::Int,
                                   upper::Bool, herm::Bool)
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

@inline function _tri_elem_generic(A::AbstractVector, ld::Int, i::Int, j::Int,
                                   tr::Bool, cj::Bool, unit::Bool)
    if i == j
        unit && return one(eltype(A))
        v = A[i * ld + i + 1]
        return cj ? _cj(v) : v
    end
    if !tr
        return A[i * ld + j + 1]
    else
        v = A[j * ld + i + 1]
        return cj ? _cj(v) : v
    end
end

# Generic rank-k single product: product X*Yᵀ where logical X,Y are n×k with
# their own transpose/conj read flags.
function _rankk1_generic_rows!(
    ::Type{T}, C::AbstractVector{T}, ldc::Int, A::AbstractVector{T}, lda::Int,
    atr::Bool, acj::Bool, B::AbstractVector{T}, ldb::Int,
    ytr::Bool, ycj::Bool, n::Int, k::Int, alpha::T, beta::T,
    upper::Bool, worker::Int, nworkers::Int,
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
    ::Type{T}, C::AbstractVector{T}, ldc::Int, A::AbstractVector{T}, lda::Int,
    atr::Bool, acj::Bool, B::AbstractVector{T}, ldb::Int,
    ytr::Bool, ycj::Bool, n::Int, k::Int, alpha::T, beta::T,
    upper::Bool, nt::Int,
) where {T}
    n == 0 && return nothing
    nt = _threadsafe_writes(C) ? min(nt, n) : 1
    if nt <= 1
        _rankk1_generic_rows!(T, C, ldc, A, lda, atr, acj, B, ldb, ytr, ycj,
                              n, k, alpha, beta, upper, 0, 1)
    else
        @sync for t in 0:(nt - 1)
            Threads.@spawn _rankk1_generic_rows!(
                T, C, ldc, A, lda, atr, acj, B, ldb, ytr, ycj,
                n, k, alpha, beta, upper, t, nt,
            )
        end
    end
    return nothing
end

function _rankk2_generic_rows!(
    ::Type{T}, C::AbstractVector{T}, ldc::Int,
    A1::AbstractVector{T}, lda1::Int, a1tr::Bool, a1cj::Bool,
    B1::AbstractVector{T}, ldb1::Int, b1tr::Bool, b1cj::Bool,
    A2::AbstractVector{T}, lda2::Int, a2tr::Bool, a2cj::Bool,
    B2::AbstractVector{T}, ldb2::Int, b2tr::Bool, b2cj::Bool,
    n::Int, k::Int, alpha::T, alpha2::T, beta_real::T,
    upper::Bool, worker::Int, nworkers::Int,
) where {T}
    i = worker
    @inbounds while i < n
        jr = upper ? (i:(n - 1)) : (0:i)
        for j in jr
            s1 = zero(T); s2 = zero(T)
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
    ::Type{T}, C::AbstractVector{T}, ldc::Int,
    A1::AbstractVector{T}, lda1::Int, a1tr::Bool, a1cj::Bool,
    B1::AbstractVector{T}, ldb1::Int, b1tr::Bool, b1cj::Bool,
    A2::AbstractVector{T}, lda2::Int, a2tr::Bool, a2cj::Bool,
    B2::AbstractVector{T}, ldb2::Int, b2tr::Bool, b2cj::Bool,
    n::Int, k::Int, alpha::T, alpha2::T, beta_real::T,
    upper::Bool, nt::Int,
) where {T}
    n == 0 && return nothing
    nt = _threadsafe_writes(C) ? min(nt, n) : 1
    if nt <= 1
        _rankk2_generic_rows!(T, C, ldc,
            A1, lda1, a1tr, a1cj, B1, ldb1, b1tr, b1cj,
            A2, lda2, a2tr, a2cj, B2, ldb2, b2tr, b2cj,
            n, k, alpha, alpha2, beta_real, upper, 0, 1)
    else
        @sync for t in 0:(nt - 1)
            Threads.@spawn _rankk2_generic_rows!(
                T, C, ldc,
                A1, lda1, a1tr, a1cj, B1, ldb1, b1tr, b1cj,
                A2, lda2, a2tr, a2cj, B2, ldb2, b2tr, b2cj,
                n, k, alpha, alpha2, beta_real, upper, t, nt,
            )
        end
    end
    return nothing
end

function _symm_generic_rows!(
    ::Type{T}, C::AbstractVector{T}, ldc::Int, A::AbstractVector{T}, lda::Int,
    B::AbstractVector{T}, ldb::Int, m::Int, n::Int, alpha::T, beta::T,
    side_left::Bool, upper::Bool, herm::Bool, worker::Int, nworkers::Int,
) where {T}
    i = worker
    @inbounds while i < m
        for j in 0:(n - 1)
            s = zero(T)
            if side_left
                for q in 0:(m - 1)
                    av = _sym_read_generic(A, lda, i, q, upper, herm)
                    s = _fmac(alpha * av, B[q * ldb + j + 1], s)
                end
            else
                for q in 0:(n - 1)
                    av = _sym_read_generic(A, lda, q, j, upper, herm)
                    s = _fmac(alpha * B[i * ldb + q + 1], av, s)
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
    ::Type{T}, C::AbstractVector{T}, ldc::Int, A::AbstractVector{T}, lda::Int,
    B::AbstractVector{T}, ldb::Int, m::Int, n::Int, alpha::T, beta::T,
    side_left::Bool, upper::Bool, herm::Bool, nt::Int,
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
        _symm_generic_rows!(T, C, ldc, A, lda, B, ldb, m, n, alpha, beta,
                            side_left, upper, herm, 0, 1)
    else
        @sync for t in 0:(nt - 1)
            Threads.@spawn _symm_generic_rows!(
                T, C, ldc, A, lda, B, ldb, m, n, alpha, beta,
                side_left, upper, herm, t, nt,
            )
        end
    end
    return nothing
end

function _trsm_generic!(
    ::Type{T}, A::AbstractVector{T}, lda::Int, X::AbstractVector{T}, ldx::Int,
    m::Int, n::Int, alpha::T, side_left::Bool, upper::Bool,
    tr::Bool, cj::Bool, unit::Bool,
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
    ::Type{T}, A::Ptr{T}, lda::Int, i::Int, j::Int,
    tr::Bool, cj::Bool, unit::Bool,
) where {T}
    if i == j
        unit && return one(T)
        v = unsafe_load(_padd(A, i * lda + i))
        return cj ? _cj(v) : v
    end
    if !tr
        return unsafe_load(_padd(A, i * lda + j))
    else
        v = unsafe_load(_padd(A, j * lda + i))
        return cj ? _cj(v) : v
    end
end

# Descriptor for a block of op(A) used as the LEFT operand of a GEMM update.
@inline function _tri_block_left(
    ::Type{T}, A::Ptr{T}, lda::Int, r0::Int, c0::Int, tr::Bool, cj::Bool,
) where {T}
    if !tr
        return (_padd(A, r0 * lda + c0), false, false)
    else
        return (_padd(A, c0 * lda + r0), true, cj)
    end
end

# Descriptor for a block of op(A) used as the RIGHT operand of a GEMM update.
@inline function _tri_block_right(
    ::Type{T}, A::Ptr{T}, lda::Int, r0::Int, c0::Int, tr::Bool, cj::Bool,
) where {T}
    if !tr
        return (_padd(A, r0 * lda + c0), false, false)
    else
        return (_padd(A, c0 * lda + r0), true, cj)
    end
end

@inline function _row_scale_add!(::Type{T}, dst::Ptr{T}, src::Ptr{T}, a::T, n::Int) where {T}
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

@inline function _row_scale_sub!(::Type{T}, dst::Ptr{T}, src::Ptr{T}, a::T, n::Int) where {T}
    if _use_simd(T)
        VW = _vw(T)
        j = 0
        while j + VW <= n
            dv = _vload(Val(VW), _padd(dst, j))
            sv = _vload(Val(VW), _padd(src, j))
            _vstore!(Val(VW), _padd(dst, j), _vsub(dv, _vscale(a, sv)))
            j += VW
        end
        while j < n
            dv = unsafe_load(dst, j + 1)
            unsafe_store!(dst, dv - a * unsafe_load(src, j + 1), j + 1)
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

function _trmm_left_diag_block!(
    ::Type{T}, A::Ptr{T}, lda::Int, B::Ptr{T}, ldb::Int,
    r0::Int, jb::Int, n::Int, tr::Bool, cj::Bool, unit::Bool, upper::Bool,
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
    ::Type{T}, A::Ptr{T}, lda::Int, B::Ptr{T}, ldb::Int,
    m::Int, c0::Int, jb::Int, tr::Bool, cj::Bool, unit::Bool, upper::Bool,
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

function _trsm_left_diag_block!(
    ::Type{T}, A::Ptr{T}, lda::Int, X::Ptr{T}, ldx::Int,
    r0::Int, jb::Int, nrhs::Int, tr::Bool, cj::Bool, unit::Bool, upper::Bool,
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

function _trsm_right_diag_block!(
    ::Type{T}, A::Ptr{T}, lda::Int, X::Ptr{T}, ldx::Int,
    m::Int, c0::Int, jb::Int, tr::Bool, cj::Bool, unit::Bool, upper::Bool,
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
    ::Type{T}, A::Ptr{T}, lda::Int, X::Ptr{T}, ldx::Int,
    m::Int, nrhs::Int, tr::Bool, cj::Bool, unit::Bool, upper::Bool,
    ap::Ptr{T}, bp::Ptr{T}, bcols::Int=_nc(T), unt::Int=1,
) where {T}
    nb = NB_TRSM
    if !upper
        j0 = 0
        while j0 < m
            jb = min(nb, m - j0)
            _trsm_left_diag_block!(T, A, lda, X, ldx, j0, jb, nrhs,
                                   tr, cj, unit, upper)
            k0 = j0 + jb
            if k0 < m
                ptr, ptr_tr, ptr_cj = _tri_block_left(T, A, lda, k0, j0, tr, cj)
                _gemm_update!(T, _padd(X, k0 * ldx), ldx, ptr, lda, ptr_tr, ptr_cj,
                              _padd(X, j0 * ldx), ldx, false, false,
                              m - k0, nrhs, jb, -one(T), ap, bp, unt, bcols)
            end
            j0 += jb
        end
    else
        j2 = m
        while j2 > 0
            j0 = max(0, j2 - nb)
            jb = j2 - j0
            _trsm_left_diag_block!(T, A, lda, X, ldx, j0, jb, nrhs,
                                   tr, cj, unit, upper)
            if j0 > 0
                ptr, ptr_tr, ptr_cj = _tri_block_left(T, A, lda, 0, j0, tr, cj)
                _gemm_update!(T, X, ldx, ptr, lda, ptr_tr, ptr_cj,
                              _padd(X, j0 * ldx), ldx, false, false,
                              j0, nrhs, jb, -one(T), ap, bp, unt, bcols)
            end
            j2 = j0
        end
    end
    return nothing
end

function _trsm_left_rec!(
    ::Type{T}, A::Ptr{T}, lda::Int, X::Ptr{T}, ldx::Int,
    m::Int, nrhs::Int, tr::Bool, cj::Bool, unit::Bool, upper::Bool,
    ap::Ptr{T}, bp::Ptr{T}, bcols::Int=_nc(T), unt::Int=1,
) where {T}
    if m <= TRSM_REC_MIN
        return _trsm_left_blocked!(T, A, lda, X, ldx, m, nrhs, tr, cj, unit,
                                   upper, ap, bp, bcols, unt)
    end
    h = _blk_split(m)
    if !upper
        _trsm_left_rec!(T, A, lda, X, ldx, h, nrhs, tr, cj, unit, upper, ap, bp, bcols, unt)
        ptr, ptr_tr, ptr_cj = _tri_block_left(T, A, lda, h, 0, tr, cj)
        _gemm_update!(T, _padd(X, h * ldx), ldx, ptr, lda, ptr_tr, ptr_cj,
                      X, ldx, false, false, m - h, nrhs, h, -one(T), ap, bp, unt, bcols)
        _trsm_left_rec!(T, _padd(A, h * lda + h), lda, _padd(X, h * ldx), ldx,
                        m - h, nrhs, tr, cj, unit, upper, ap, bp, bcols, unt)
    else
        _trsm_left_rec!(T, _padd(A, h * lda + h), lda, _padd(X, h * ldx), ldx,
                        m - h, nrhs, tr, cj, unit, upper, ap, bp, bcols, unt)
        ptr, ptr_tr, ptr_cj = _tri_block_left(T, A, lda, 0, h, tr, cj)
        _gemm_update!(T, X, ldx, ptr, lda, ptr_tr, ptr_cj,
                      _padd(X, h * ldx), ldx, false, false,
                      h, nrhs, m - h, -one(T), ap, bp, unt, bcols)
        _trsm_left_rec!(T, A, lda, X, ldx, h, nrhs, tr, cj, unit, upper, ap, bp, bcols, unt)
    end
    return nothing
end

function _trsm_right_blocked!(
    ::Type{T}, A::Ptr{T}, lda::Int, X::Ptr{T}, ldx::Int,
    m::Int, n::Int, tr::Bool, cj::Bool, unit::Bool, upper::Bool,
    ap::Ptr{T}, bp::Ptr{T}, bcols::Int=_nc(T), unt::Int=1,
) where {T}
    nb = NB_TRSM
    if !upper
        jb_end = n
        while jb_end > 0
            j0 = max(0, jb_end - nb)
            jb = jb_end - j0
            _trsm_right_diag_block!(T, A, lda, X, ldx, m, j0, jb,
                                    tr, cj, unit, upper)
            if j0 > 0
                ptr, ptr_tr, ptr_cj = _tri_block_right(T, A, lda, j0, 0, tr, cj)
                _gemm_update!(T, X, ldx, _padd(X, j0), ldx, false, false,
                              ptr, lda, ptr_tr, ptr_cj,
                              m, j0, jb, -one(T), ap, bp, unt, bcols)
            end
            jb_end = j0
        end
    else
        j0 = 0
        while j0 < n
            jb = min(nb, n - j0)
            _trsm_right_diag_block!(T, A, lda, X, ldx, m, j0, jb,
                                    tr, cj, unit, upper)
            if j0 + jb < n
                ptr, ptr_tr, ptr_cj = _tri_block_right(T, A, lda, j0, j0 + jb, tr, cj)
                _gemm_update!(T, _padd(X, j0 + jb), ldx, _padd(X, j0), ldx, false, false,
                              ptr, lda, ptr_tr, ptr_cj,
                              m, n - j0 - jb, jb, -one(T), ap, bp, unt, bcols)
            end
            j0 += jb
        end
    end
    return nothing
end

function _trsm_right_rec!(
    ::Type{T}, A::Ptr{T}, lda::Int, X::Ptr{T}, ldx::Int,
    m::Int, n::Int, tr::Bool, cj::Bool, unit::Bool, upper::Bool,
    ap::Ptr{T}, bp::Ptr{T}, bcols::Int=_nc(T), unt::Int=1,
) where {T}
    if n <= TRSM_REC_MIN
        return _trsm_right_blocked!(T, A, lda, X, ldx, m, n, tr, cj, unit,
                                    upper, ap, bp, bcols, unt)
    end
    h = _blk_split(n)
    if !upper
        _trsm_right_rec!(T, _padd(A, h * lda + h), lda, _padd(X, h), ldx,
                         m, n - h, tr, cj, unit, upper, ap, bp, bcols, unt)
        ptr, ptr_tr, ptr_cj = _tri_block_right(T, A, lda, h, 0, tr, cj)
        _gemm_update!(T, X, ldx, _padd(X, h), ldx, false, false,
                      ptr, lda, ptr_tr, ptr_cj,
                      m, h, n - h, -one(T), ap, bp, unt, bcols)
        _trsm_right_rec!(T, A, lda, X, ldx, m, h, tr, cj, unit, upper, ap, bp, bcols, unt)
    else
        _trsm_right_rec!(T, A, lda, X, ldx, m, h, tr, cj, unit, upper, ap, bp, bcols, unt)
        ptr, ptr_tr, ptr_cj = _tri_block_right(T, A, lda, 0, h, tr, cj)
        _gemm_update!(T, _padd(X, h), ldx, X, ldx, false, false,
                      ptr, lda, ptr_tr, ptr_cj,
                      m, n - h, h, -one(T), ap, bp, unt, bcols)
        _trsm_right_rec!(T, _padd(A, h * lda + h), lda, _padd(X, h), ldx,
                         m, n - h, tr, cj, unit, upper, ap, bp, bcols, unt)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Public GEMM
# ---------------------------------------------------------------------------

function gemm!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer,
    A::AbstractVector{T}, lda::Integer, B::AbstractVector{T}, ldb::Integer,
    m::Integer, n::Integer, k::Integer, alpha=one(T), beta=zero(T);
    transa::Char='N', transb::Char='N', threads::Integer=1,
) where {T}
    mi, ni, ki = Int(m), Int(n), Int(k)
    lci, lai, lbi = Int(ldc), Int(lda), Int(ldb)
    ta = _trans_code(transa); tb = _trans_code(transb)
    _check_gemm_trans(C, lci, A, lai, B, lbi, mi, ni, ki, ta, tb)
    a = T(alpha); b = T(beta)
    nt = _resolve_threads(ws, threads)
    (mi == 0 || ni == 0) && return C
    atr, acj = _trans_flags(ta)
    btr, bcj = _trans_flags(tb)
    if !_use_packed(T, C, A, B)
        _gemm_generic!(T, C, lci, A, lai, B, lbi, mi, ni, ki, a, b,
                       atr, acj, btr, bcj, nt)
        return C
    end
    GC.@preserve C A B ws begin
        cptr = pointer(C)
        if ki == 0 || iszero(a)
            _scale_full!(T, cptr, lci, mi, ni, b)
            return C
        end
        _scale_full!(T, cptr, lci, mi, ni, b)
        ctx = _GemmCtx{T}(
            cptr, lci, pointer(A), lai, atr, acj, false, false,
            pointer(B), lbi, btr, bcj, false, false,
            mi, ni, ki, a, 0, false, pointer(ws.a), pointer(ws.b),
        )
        _gemm_packed_core!(ctx, nt)
    end
    return C
end

function gemm_nn!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer, A::AbstractVector{T},
    lda::Integer, B::AbstractVector{T}, ldb::Integer, m::Integer, n::Integer,
    k::Integer, alpha=one(T), beta=zero(T); threads::Integer=1,
) where {T}
    return gemm!(ws, C, ldc, A, lda, B, ldb, m, n, k, alpha, beta;
                 transa='N', transb='N', threads=threads)
end

function gemm_nt!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer, A::AbstractVector{T},
    lda::Integer, B::AbstractVector{T}, ldb::Integer, m::Integer, n::Integer,
    k::Integer, alpha=one(T), beta=zero(T); threads::Integer=1,
) where {T}
    return gemm!(ws, C, ldc, A, lda, B, ldb, m, n, k, alpha, beta;
                 transa='N', transb='T', threads=threads)
end

function gemm_tn!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer, A::AbstractVector{T},
    lda::Integer, B::AbstractVector{T}, ldb::Integer, m::Integer, n::Integer,
    k::Integer, alpha=one(T), beta=zero(T); threads::Integer=1,
) where {T}
    return gemm!(ws, C, ldc, A, lda, B, ldb, m, n, k, alpha, beta;
                 transa='T', transb='N', threads=threads)
end

function gemm_tt!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer, A::AbstractVector{T},
    lda::Integer, B::AbstractVector{T}, ldb::Integer, m::Integer, n::Integer,
    k::Integer, alpha=one(T), beta=zero(T); threads::Integer=1,
) where {T}
    return gemm!(ws, C, ldc, A, lda, B, ldb, m, n, k, alpha, beta;
                 transa='T', transb='T', threads=threads)
end

# ---------------------------------------------------------------------------
# Symmetric / Hermitian rank-k updates
# ---------------------------------------------------------------------------

function _scale_tri_generic!(::Type{T}, C::AbstractVector{T}, ldc::Int, n::Int,
                              beta::T, upper::Bool) where {T}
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
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer,
    A::AbstractVector{T}, lda::Integer, n::Integer, k::Integer,
    alpha=one(T), beta=zero(T);
    uplo::Char='L', trans::Char='N', threads::Integer=1,
) where {T}
    ni, ki = Int(n), Int(k)
    lci, lai = Int(ldc), Int(lda)
    trc = _trans_code(trans)
    # Real scalars: 'C' is a synonym for 'T' (as in reference BLAS).
    trc == 2 && !(T <: Complex) && (trc = 1)
    trc == 2 && throw(ArgumentError("SYRK trans must be 'N' or 'T' for complex scalars"))
    upper = uplo == 'U' || uplo == 'u'
    (uplo == 'L' || uplo == 'l' || upper) ||
        throw(ArgumentError("uplo must be 'L' or 'U'"))
    _check_syrk_trans(C, lci, A, lai, ni, ki, trc)
    a = T(alpha); b = T(beta)
    nt = _resolve_threads(ws, threads)
    ni == 0 && return C
    trT = trc == 1
    if !_use_packed(T, C, A)
        if ki == 0 || iszero(a)
            _scale_tri_generic!(T, C, lci, ni, b, upper)
            return C
        end
        _rankk1_generic!(T, C, lci, A, lai, trT, false, A, lai, trT, false,
                         ni, ki, a, b, upper, nt)
        return C
    end
    GC.@preserve C A ws begin
        cptr = pointer(C)
        if ki == 0 || iszero(a)
            _scale_tri!(T, cptr, lci, ni, b, upper)
            return C
        end
        _scale_tri!(T, cptr, lci, ni, b, upper)
        ctx = _GemmCtx{T}(
            cptr, lci, pointer(A), lai, trT, false, false, false,
            pointer(A), lai, !trT, false, false, false,
            ni, ni, ki, a, upper ? 2 : 1, upper, pointer(ws.a), pointer(ws.b),
        )
        _gemm_packed_core!(ctx, nt)
    end
    return C
end

function syrk_lower!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer,
    A::AbstractVector{T}, lda::Integer, n::Integer, k::Integer,
    alpha=one(T), beta=zero(T); threads::Integer=1,
) where {T}
    return syrk!(ws, C, ldc, A, lda, n, k, alpha, beta;
                 uplo='L', trans='N', threads=threads)
end

function syrk_upper!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer,
    A::AbstractVector{T}, lda::Integer, n::Integer, k::Integer,
    alpha=one(T), beta=zero(T); threads::Integer=1,
) where {T}
    return syrk!(ws, C, ldc, A, lda, n, k, alpha, beta;
                 uplo='U', trans='N', threads=threads)
end

function syr2k!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer,
    A::AbstractVector{T}, lda::Integer, B::AbstractVector{T}, ldb::Integer,
    n::Integer, k::Integer, alpha=one(T), beta=zero(T);
    uplo::Char='L', trans::Char='N', threads::Integer=1,
) where {T}
    ni, ki = Int(n), Int(k)
    lci, lai, lbi = Int(ldc), Int(lda), Int(ldb)
    trc = _trans_code(trans)
    # Real scalars: 'C' is a synonym for 'T' (as in reference BLAS).
    trc == 2 && !(T <: Complex) && (trc = 1)
    trc == 2 && throw(ArgumentError("SYR2K trans must be 'N' or 'T' for complex scalars"))
    upper = uplo == 'U' || uplo == 'u'
    (uplo == 'L' || uplo == 'l' || upper) ||
        throw(ArgumentError("uplo must be 'L' or 'U'"))
    _check_syr2k_trans(C, lci, A, lai, B, lbi, ni, ki, trc)
    a = T(alpha); b = T(beta)
    nt = _resolve_threads(ws, threads)
    ni == 0 && return C
    trT = trc == 1
    if !_use_packed(T, C, A, B)
        if ki == 0 || iszero(a)
            _scale_tri_generic!(T, C, lci, ni, b, upper)
            return C
        end
        _rankk2_generic!(T, C, lci,
            A, lai, trT, false, B, lbi, trT, false,
            B, lbi, trT, false, A, lai, trT, false,
            ni, ki, a, a, b, upper, nt)
        return C
    end
    GC.@preserve C A B ws begin
        cptr = pointer(C)
        if ki == 0 || iszero(a)
            _scale_tri!(T, cptr, lci, ni, b, upper)
            return C
        end
        _scale_tri!(T, cptr, lci, ni, b, upper)
        mode = upper ? 2 : 1
        ctx1 = _GemmCtx{T}(
            cptr, lci, pointer(A), lai, trT, false, false, false,
            pointer(B), lbi, !trT, false, false, false,
            ni, ni, ki, a, mode, upper, pointer(ws.a), pointer(ws.b),
        )
        _gemm_packed_core!(ctx1, nt)
        ctx2 = _GemmCtx{T}(
            cptr, lci, pointer(B), lbi, trT, false, false, false,
            pointer(A), lai, !trT, false, false, false,
            ni, ni, ki, a, mode, upper, pointer(ws.a), pointer(ws.b),
        )
        _gemm_packed_core!(ctx2, nt)
    end
    return C
end

function herk!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer,
    A::AbstractVector{T}, lda::Integer, n::Integer, k::Integer,
    alpha=one(real(T)), beta=zero(real(T));
    uplo::Char='L', trans::Char='N', threads::Integer=1,
) where {T}
    ni, ki = Int(n), Int(k)
    lci, lai = Int(ldc), Int(lda)
    trc = _trans_code(trans)
    upper = uplo == 'U' || uplo == 'u'
    (uplo == 'L' || uplo == 'l' || upper) ||
        throw(ArgumentError("uplo must be 'L' or 'U'"))
    # Standard HERK accepts N/C; for real scalars T is identical to C. A plain
    # transpose is rejected for complex scalars rather than treated as C.
    (T <: Complex && trc == 1) &&
        throw(ArgumentError("HERK trans must be 'N' or 'C' for complex scalars"))
    _check_syrk_trans(C, lci, A, lai, ni, ki, trc == 0 ? 0 : 1)
    (isreal(alpha) && isreal(beta)) ||
        throw(ArgumentError("HERK alpha and beta must be real"))
    ar = convert(real(T), real(alpha))
    br = convert(real(T), real(beta))
    a = T(ar); b = T(br)
    nt = _resolve_threads(ws, threads)
    ni == 0 && return C
    # Reference BLAS leaves C untouched (diagonal included) in this case.
    (ki == 0 || iszero(a)) && isone(b) && return C
    trC = trc != 0
    if !_use_packed(T, C, A)
        if ki == 0 || iszero(a)
            _scale_tri_generic!(T, C, lci, ni, b, upper)
            _project_hermitian_diag_generic!(T, C, lci, ni)
            return C
        end
        _rankk1_generic!(T, C, lci, A, lai, trC, trC, A, lai, trC, !trC,
                         ni, ki, a, b, upper, nt)
        _project_hermitian_diag_generic!(T, C, lci, ni)
        return C
    end
    GC.@preserve C A ws begin
        cptr = pointer(C)
        if ki == 0 || iszero(a)
            _scale_tri!(T, cptr, lci, ni, b, upper)
            _project_hermitian_diag!(T, cptr, lci, ni)
            return C
        end
        _scale_tri!(T, cptr, lci, ni, b, upper)
        ctx = _GemmCtx{T}(
            cptr, lci, pointer(A), lai, trC, trC, false, false,
            pointer(A), lai, !trC, !trC, false, false,
            ni, ni, ki, a, upper ? 2 : 1, upper, pointer(ws.a), pointer(ws.b),
        )
        _gemm_packed_core!(ctx, nt)
        _project_hermitian_diag!(T, cptr, lci, ni)
    end
    return C
end

function her2k!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer,
    A::AbstractVector{T}, lda::Integer, B::AbstractVector{T}, ldb::Integer,
    n::Integer, k::Integer, alpha=one(T), beta=zero(real(T));
    uplo::Char='L', trans::Char='N', threads::Integer=1,
) where {T}
    ni, ki = Int(n), Int(k)
    lci, lai, lbi = Int(ldc), Int(lda), Int(ldb)
    trc = _trans_code(trans)
    upper = uplo == 'U' || uplo == 'u'
    (uplo == 'L' || uplo == 'l' || upper) ||
        throw(ArgumentError("uplo must be 'L' or 'U'"))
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
    if !_use_packed(T, C, A, B)
        if ki == 0 || iszero(a)
            _scale_tri_generic!(T, C, lci, ni, b, upper)
            _project_hermitian_diag_generic!(T, C, lci, ni)
            return C
        end
        _rankk2_generic!(T, C, lci,
            A, lai, trC, trC, B, lbi, trC, !trC,
            B, lbi, trC, trC, A, lai, trC, !trC,
            ni, ki, a, _cj(a), b, upper, nt)
        _project_hermitian_diag_generic!(T, C, lci, ni)
        return C
    end
    GC.@preserve C A B ws begin
        cptr = pointer(C)
        if ki == 0 || iszero(a)
            _scale_tri!(T, cptr, lci, ni, b, upper)
            _project_hermitian_diag!(T, cptr, lci, ni)
            return C
        end
        _scale_tri!(T, cptr, lci, ni, b, upper)
        mode = upper ? 2 : 1
        ctx1 = _GemmCtx{T}(
            cptr, lci, pointer(A), lai, trC, trC, false, false,
            pointer(B), lbi, !trC, !trC, false, false,
            ni, ni, ki, a, mode, upper, pointer(ws.a), pointer(ws.b),
        )
        _gemm_packed_core!(ctx1, nt)
        ctx2 = _GemmCtx{T}(
            cptr, lci, pointer(B), lbi, trC, trC, false, false,
            pointer(A), lai, !trC, !trC, false, false,
            ni, ni, ki, _cj(a), mode, upper, pointer(ws.a), pointer(ws.b),
        )
        _gemm_packed_core!(ctx2, nt)
        _project_hermitian_diag!(T, cptr, lci, ni)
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

function _project_hermitian_diag_generic!(::Type{T}, C::AbstractVector{T}, ldc::Int, n::Int) where {T}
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
    ::Type{T}, ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer,
    A::AbstractVector{T}, lda::Integer, B::AbstractVector{T}, ldb::Integer,
    m::Integer, n::Integer, alpha, beta, side::Char, uplo::Char,
    herm::Bool, threads::Integer,
) where {T}
    mi, ni = Int(m), Int(n)
    lci, lai, lbi = Int(ldc), Int(lda), Int(ldb)
    side_left = side == 'L' || side == 'l'
    (side_left || side == 'R' || side == 'r') ||
        throw(ArgumentError("side must be 'L' or 'R'"))
    upper = uplo == 'U' || uplo == 'u'
    (uplo == 'L' || uplo == 'l' || upper) ||
        throw(ArgumentError("uplo must be 'L' or 'U'"))
    _check_symm(C, lci, A, lai, B, lbi, mi, ni; side_left=side_left)
    a = T(alpha); b = T(beta)
    nt = _resolve_threads(ws, threads)
    (mi == 0 || ni == 0) && return C
    if !_use_packed(T, C, A, B)
        _symm_generic!(T, C, lci, A, lai, B, lbi, mi, ni, a, b,
                       side_left, upper, herm, nt)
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
                cptr, lci, pointer(A), lai, false, false, true, herm,
                pointer(B), lbi, false, false, false, false,
                mi, ni, kk, a, 0, upper, pointer(ws.a), pointer(ws.b),
            )
        else
            ctx = _GemmCtx{T}(
                cptr, lci, pointer(B), lbi, false, false, false, false,
                pointer(A), lai, false, false, true, herm,
                mi, ni, kk, a, 0, upper, pointer(ws.a), pointer(ws.b),
            )
        end
        _gemm_packed_core!(ctx, nt)
    end
    return C
end

function symm!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer,
    A::AbstractVector{T}, lda::Integer, B::AbstractVector{T}, ldb::Integer,
    m::Integer, n::Integer, alpha=one(T), beta=zero(T);
    side::Char='L', uplo::Char='L', threads::Integer=1,
) where {T}
    return _symm_impl!(T, ws, C, ldc, A, lda, B, ldb, m, n, alpha, beta,
                       side, uplo, false, threads)
end

function hemm!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer,
    A::AbstractVector{T}, lda::Integer, B::AbstractVector{T}, ldb::Integer,
    m::Integer, n::Integer, alpha=one(T), beta=zero(T);
    side::Char='L', uplo::Char='L', threads::Integer=1,
) where {T}
    return _symm_impl!(T, ws, C, ldc, A, lda, B, ldb, m, n, alpha, beta,
                       side, uplo, true, threads)
end

# ---------------------------------------------------------------------------
# TRMM / TRSM
# ---------------------------------------------------------------------------

function _trmm_left_rec!(
    ::Type{T}, A::Ptr{T}, lda::Int, B::Ptr{T}, ldb::Int,
    m::Int, n::Int, tr::Bool, cj::Bool, unit::Bool, upper::Bool,
    ap::Ptr{T}, bp::Ptr{T}, bcols::Int=_nc(T), unt::Int=1,
) where {T}
    if m <= TRSM_LEAF
        return _trmm_left_diag_block!(T, A, lda, B, ldb, 0, m, n, tr, cj, unit, upper)
    end
    h = _blk_split(m)
    if !upper
        _trmm_left_rec!(T, _padd(A, h * lda + h), lda, _padd(B, h * ldb), ldb,
                        m - h, n, tr, cj, unit, upper, ap, bp, bcols, unt)
        ptr, ptr_tr, ptr_cj = _tri_block_left(T, A, lda, h, 0, tr, cj)
        _gemm_update!(T, _padd(B, h * ldb), ldb, ptr, lda, ptr_tr, ptr_cj,
                      B, ldb, false, false,
                      m - h, n, h, one(T), ap, bp, unt, bcols)
        _trmm_left_rec!(T, A, lda, B, ldb, h, n, tr, cj, unit, upper, ap, bp, bcols, unt)
    else
        _trmm_left_rec!(T, A, lda, B, ldb, h, n, tr, cj, unit, upper, ap, bp, bcols, unt)
        ptr, ptr_tr, ptr_cj = _tri_block_left(T, A, lda, 0, h, tr, cj)
        _gemm_update!(T, B, ldb, ptr, lda, ptr_tr, ptr_cj,
                      _padd(B, h * ldb), ldb, false, false,
                      h, n, m - h, one(T), ap, bp, unt, bcols)
        _trmm_left_rec!(T, _padd(A, h * lda + h), lda, _padd(B, h * ldb), ldb,
                        m - h, n, tr, cj, unit, upper, ap, bp, bcols, unt)
    end
    return nothing
end

function _trmm_right_rec!(
    ::Type{T}, A::Ptr{T}, lda::Int, B::Ptr{T}, ldb::Int,
    m::Int, n::Int, tr::Bool, cj::Bool, unit::Bool, upper::Bool,
    ap::Ptr{T}, bp::Ptr{T}, bcols::Int=_nc(T), unt::Int=1,
) where {T}
    if n <= TRSM_LEAF
        return _trmm_right_diag_block!(T, A, lda, B, ldb, m, 0, n, tr, cj, unit, upper)
    end
    h = _blk_split(n)
    if !upper
        _trmm_right_rec!(T, A, lda, B, ldb, m, h, tr, cj, unit, upper, ap, bp, bcols, unt)
        ptr, ptr_tr, ptr_cj = _tri_block_right(T, A, lda, h, 0, tr, cj)
        _gemm_update!(T, B, ldb, _padd(B, h), ldb, false, false,
                      ptr, lda, ptr_tr, ptr_cj,
                      m, h, n - h, one(T), ap, bp, unt, bcols)
        _trmm_right_rec!(T, _padd(A, h * lda + h), lda, _padd(B, h), ldb,
                         m, n - h, tr, cj, unit, upper, ap, bp, bcols, unt)
    else
        _trmm_right_rec!(T, _padd(A, h * lda + h), lda, _padd(B, h), ldb,
                         m, n - h, tr, cj, unit, upper, ap, bp, bcols, unt)
        ptr, ptr_tr, ptr_cj = _tri_block_right(T, A, lda, 0, h, tr, cj)
        _gemm_update!(T, _padd(B, h), ldb, B, ldb, false, false,
                      ptr, lda, ptr_tr, ptr_cj,
                      m, n - h, h, one(T), ap, bp, unt, bcols)
        _trmm_right_rec!(T, A, lda, B, ldb, m, h, tr, cj, unit, upper, ap, bp, bcols, unt)
    end
    return nothing
end

function _tri_threaded!(
    ::Type{T}, ws::Workspace{T}, A::AbstractVector{T}, lda::Integer,
    X::AbstractVector{T}, ldx::Integer, m::Int, n::Int, side_left::Bool,
    tr::Bool, cj::Bool, unit::Bool, upper::Bool, nt::Int,
    trmm::Bool,
) where {T}
    apbase = pointer(ws.a)
    bpbase = pointer(ws.b)
    MCv = _mc(T); NCv = _nc(T); NRv = _nr(T); KCPT = _kcp(T)
    # Too few RHS columns to split well on the left: solve serially but run
    # the trailing GEMM updates threaded (they split rows when narrow).
    # Not worth spawning tasks for small solves (cf. Zig's MIN_PANEL).
    widemul(m, n) * (side_left ? m : n) < 2 * _MIN_THREAD_WORK && (nt = 1)
    # Too few RHS columns (left) or rows (right) to split well: solve serially
    # but run the trailing GEMM updates threaded.
    unt = nt > 1 && (side_left ? n < 8 * nt : m < nt) ? nt : 1
    if nt <= 1 || unt > 1
        if trmm
            if side_left
                _trmm_left_rec!(T, pointer(A), Int(lda), pointer(X), Int(ldx),
                                m, n, tr, cj, unit, upper, apbase, bpbase, NCv, unt)
            else
                _trmm_right_rec!(T, pointer(A), Int(lda), pointer(X), Int(ldx),
                                 m, n, tr, cj, unit, upper, apbase, bpbase, NCv, unt)
            end
        else
            if side_left
                _trsm_left_rec!(T, pointer(A), Int(lda), pointer(X), Int(ldx),
                                m, n, tr, cj, unit, upper, apbase, bpbase, NCv, unt)
            else
                _trsm_right_rec!(T, pointer(A), Int(lda), pointer(X), Int(ldx),
                                 m, n, tr, cj, unit, upper, apbase, bpbase, NCv, unt)
            end
        end
        return nothing
    end
    if side_left
        # Split columns of X; chunks bounded by NC so per-worker B panels fit.
        base = 0
        while base < n
            chunk = min(NCv, n - base)
            nworkers = min(nt, max(1, cld(chunk, 8)))
            sw = cld(chunk, nworkers)
            bstride = _align_up(sw, NRv)
            @sync for t in 0:(nworkers - 1)
                c0 = t * sw
                if c0 < chunk
                    c1 = min(chunk, c0 + sw)
                    r = c1 - c0
                    apw = _padd(apbase, t * MCv * KCPT)
                    bpw = _padd(bpbase, t * KCPT * bstride)
                    Threads.@spawn begin
                        if trmm
                            _trmm_left_rec!(
                                T, pointer(A), Int(lda),
                                _padd(pointer(X), base + c0), Int(ldx),
                                m, r, tr, cj, unit, upper, apw, bpw, bstride, 1,
                            )
                        else
                            _trsm_left_rec!(
                                T, pointer(A), Int(lda),
                                _padd(pointer(X), base + c0), Int(ldx),
                                m, r, tr, cj, unit, upper, apw, bpw, bstride, 1,
                            )
                        end
                    end
                end
            end
            base += chunk
        end
    else
        # Split rows of X. Each task owns a `segcols`-wide packed-B slot, and
        # its GEMM updates are chunked to that width (see `_gemm_update!`).
        segcols = _tri_segcols(T)
        nworkers = min(nt, max(1, m))
        sw = cld(m, nworkers)
        @sync for t in 0:(nworkers - 1)
            r0 = t * sw
            if r0 < m
                r = min(sw, m - r0)
                apw = _padd(apbase, t * MCv * KCPT)
                bpw = _padd(bpbase, t * KCPT * segcols)
                Threads.@spawn begin
                    if trmm
                        _trmm_right_rec!(
                            T, pointer(A), Int(lda),
                            _padd(pointer(X), r0 * Int(ldx)), Int(ldx),
                            r, n, tr, cj, unit, upper, apw, bpw, segcols,
                        )
                    else
                        _trsm_right_rec!(
                            T, pointer(A), Int(lda),
                            _padd(pointer(X), r0 * Int(ldx)), Int(ldx),
                            r, n, tr, cj, unit, upper, apw, bpw, segcols,
                        )
                    end
                end
            end
        end
    end
    return nothing
end

function trmm!(
    ws::Workspace{T}, A::AbstractVector{T}, lda::Integer,
    B::AbstractVector{T}, ldb::Integer, m::Integer, n::Integer,
    alpha=one(T);
    side::Char='L', uplo::Char='L', transa::Char='N', diag::Char='N',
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
    (diag == 'N' || diag == 'n' || unit) ||
        throw(ArgumentError("diag must be 'N' or 'U'"))
    _check_tri(B, lbi, A, lai, mi, ni; side_left=side_left)
    a = T(alpha)
    nt = _resolve_threads(ws, threads)
    (mi == 0 || ni == 0) && return B
    tr = trc != 0; cj = trc == 2
    upper = tr ? !upper_stored : upper_stored
    if !_use_packed(T, A, B)
        if !iszero(a)
            _trmm_generic_direct!(T, A, lai, B, lbi, mi, ni, a,
                                  side_left, upper, tr, cj, unit)
        else
            @inbounds for i in 0:(mi - 1), j in 0:(ni - 1)
                B[i * lbi + j + 1] = zero(T)
            end
        end
        return B
    end
    GC.@preserve A B ws begin
        bptr = pointer(B)
        if iszero(a)
            _scale_full!(T, bptr, lbi, mi, ni, zero(T))
            return B
        end
        if a != one(T)
            _scale_full!(T, bptr, lbi, mi, ni, a)
        end
        _tri_threaded!(T, ws, A, lai, B, lbi, mi, ni, side_left,
                       tr, cj, unit, upper, nt, true)
    end
    return B
end

function trsm!(
    ws::Workspace{T}, A::AbstractVector{T}, lda::Integer,
    X::AbstractVector{T}, ldx::Integer, m::Integer, n::Integer,
    alpha=one(T);
    side::Char='L', uplo::Char='L', transa::Char='N', diag::Char='N',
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
    (diag == 'N' || diag == 'n' || unit) ||
        throw(ArgumentError("diag must be 'N' or 'U'"))
    _check_tri(X, lxi, A, lai, mi, ni; side_left=side_left)
    a = T(alpha)
    nt = _resolve_threads(ws, threads)
    (mi == 0 || ni == 0) && return X
    tr = trc != 0; cj = trc == 2
    upper = tr ? !upper_stored : upper_stored
    if !_use_packed(T, A, X)
        _trsm_generic!(T, A, lai, X, lxi, mi, ni, a, side_left, upper,
                       tr, cj, unit)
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
        _tri_threaded!(T, ws, A, lai, X, lxi, mi, ni, side_left,
                       tr, cj, unit, upper, nt, false)
    end
    return X
end

function trsm_lower!(
    ws::Workspace{T}, L::AbstractVector{T}, ldl::Integer,
    X::AbstractVector{T}, ldx::Integer, n::Integer, nrhs::Integer,
    alpha=one(T); threads::Integer=1,
) where {T}
    return trsm!(ws, L, ldl, X, ldx, n, nrhs, alpha;
                 side='L', uplo='L', transa='N', diag='N', threads=threads)
end

function trsm_upper!(
    ws::Workspace{T}, U::AbstractVector{T}, ldu::Integer,
    X::AbstractVector{T}, ldx::Integer, n::Integer, nrhs::Integer,
    alpha=one(T); threads::Integer=1,
) where {T}
    return trsm!(ws, U, ldu, X, ldx, n, nrhs, alpha;
                 side='L', uplo='U', transa='N', diag='N', threads=threads)
end

# Generic (non-packed) TRMM helper.
function _trmm_generic_direct!(
    ::Type{T}, A::AbstractVector{T}, lda::Int, B::AbstractVector{T}, ldb::Int,
    m::Int, n::Int, alpha::T, side_left::Bool, upper::Bool,
    tr::Bool, cj::Bool, unit::Bool,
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
