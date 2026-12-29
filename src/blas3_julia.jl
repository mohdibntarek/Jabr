# Pure-Julia dense BLAS-3 kernels (zero external dependencies).
#
# Row-major flat buffers with explicit leading dimensions (`ld` in elements).
# Float32/Float64 use packed Goto/BLIS-style blocking and register-shaped
# microkernels built from LLVM-vectorizable `NTuple` accumulators. Other scalar
# types use a generic scalar fallback with the same row-major API and no
# precision conversion.

module JuliaBlas3

export Workspace, gemm_nn!, gemm_nt!, syrk_lower!, trsm_lower!, trsm_upper!

const RealT = Union{Float32,Float64}
const MR = 6
const KUNROLL = 4
const MC = 96
const KC = 256
const NC = 512
const SB = 96
const NB_TRSM = 64
# SYRK packs up to SB rows into each thread's MC-row packed-A panel.
SB <= MC || error("SB must be <= MC")
# _pack_a! writes whole MR-row groups into each thread's MC-row panel.
MC % MR == 0 || error("MC must be a multiple of MR")

@inline _vw(::Type{Float64}) = 4
@inline _vw(::Type{Float32}) = 8
@inline _nr(::Type{T}) where {T} = 2 * _vw(T)
@inline _kcp(::Type{T}) where {T} = cld(KC, KUNROLL) * KUNROLL

@inline _padd(p::Ptr{T}, n::Integer) where {T} = p + n * sizeof(T)

@inline _vload(::Val{N}, p::Ptr{T}) where {N,T} = unsafe_load(Ptr{NTuple{N,T}}(p))
@inline function _vstore!(::Val{N}, p::Ptr{T}, v::NTuple{N,T}) where {N,T}
    unsafe_store!(Ptr{NTuple{N,T}}(p), v)
    return nothing
end
@inline _vzero(::Val{N}, ::Type{T}) where {N,T} = ntuple(_ -> zero(T), Val(N))
@inline _vadd(a::NTuple{N,T}, b::NTuple{N,T}) where {N,T} =
    ntuple(i -> a[i] + b[i], Val(N))
@inline _vmuladd(a::T, v::NTuple{N,T}, c::NTuple{N,T}) where {N,T} =
    ntuple(i -> muladd(a, v[i], c[i]), Val(N))

@inline _use_simd(::Type{T}) where {T} = T === Float32 || T === Float64

# The SIMD path works on raw host pointers and assumes unit-stride memory. Only
# `Vector`s and unit-stride views of `Array`s qualify; anything else (strided
# views, device arrays, other `AbstractVector`s) takes the generic path.
@inline _unit_stride(x::Vector) = true
@inline _unit_stride(x::SubArray{<:Any,1,<:Array}) = x isa StridedVector && stride(x, 1) == 1
@inline _unit_stride(x::AbstractVector) = false

# Threaded generic kernels write different elements of C from different tasks;
# that is only safe when every element has its own memory (not e.g. BitVector).
@inline _threadsafe_writes(C::AbstractVector) = C isa StridedArray
@inline _use_simd(::Type{T}, xs::AbstractVector...) where {T} =
    _use_simd(T) && all(_unit_stride, xs)

@inline function _overlap(a::Vector, b::Vector)
    (isempty(a) || isempty(b)) && return false
    pa, pb = UInt(pointer(a)), UInt(pointer(b))
    return pa < pb + sizeof(b) && pb < pa + sizeof(a)
end

# Workspace buffers are private scratch space: don't resize them, and don't
# share them between workspaces used concurrently (the kernels re-check sizes
# before packing, but sharing races).
struct Workspace{T}
    a::Vector{T}
    b::Vector{T}
    max_threads::Int

    # Validated so that a hand-built workspace can never under-size the buffers
    # the raw-pointer SIMD kernels pack into.
    function Workspace{T}(a::Vector{T}, b::Vector{T}, max_threads::Integer) where {T}
        mt = Int(max_threads)
        mt >= 1 || throw(ArgumentError("max_threads must be >= 1"))
        if _use_simd(T)
            length(a) >= Base.checked_mul(mt, MC * _kcp(T)) ||
                throw(ArgumentError("workspace A buffer too small for max_threads=$mt"))
            length(b) >= _kcp(T) * cld(NC, _nr(T)) * _nr(T) ||
                throw(ArgumentError("workspace B buffer too small"))
            # Packing A must never overwrite the packed B panel.
            _overlap(a, b) && throw(ArgumentError("workspace A and B buffers must not overlap"))
        end
        return new{T}(a, b, mt)
    end
end

function Workspace(::Type{T}, max_threads::Integer=1) where {T}
    mt = max(1, Int(max_threads))
    if _use_simd(T)
        kcp = _kcp(T)
        nr = _nr(T)
        # Checked: a wrapped size would silently under-allocate the panels.
        a = Vector{T}(undef, Base.checked_mul(mt, MC * kcp))
        b = Vector{T}(undef, kcp * cld(NC, nr) * nr)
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
    # The buffers are plain Vectors and could have been resized after
    # construction; the raw-pointer SIMD path relies on these sizes.
    if _use_simd(T)
        (length(ws.a) >= nt * MC * _kcp(T) && length(ws.b) >= _kcp(T) * cld(NC, _nr(T)) * _nr(T)) ||
            throw(ArgumentError("workspace buffers were resized below their required size"))
    end
    return nt
end

# ---------------------------------------------------------------------------
# Dimension checks
# ---------------------------------------------------------------------------

# Minimum buffer length for a `rows × cols` row-major block with leading
# dimension `ld` (rows, cols ≥ 1). Checked arithmetic so huge `ld` values
# cannot wrap and let an undersized buffer reach the raw-pointer kernels.
@inline function _fits(buf, rows::Int, ld::Int, cols::Int)
    need, o1 = Base.mul_with_overflow(rows - 1, ld)
    need, o2 = Base.add_with_overflow(need, cols)
    return !(o1 | o2) && length(buf) >= need
end

# `B` is `k×n` (NN) or, with `transpose_b`, `n×k` (NT).
@inline function _check_gemm(C, ldc, A, lda, B, ldb, m, n, k, transpose_b::Bool)
    # The kernels use 1-based linear offsets (`i * ld + j + 1`).
    Base.require_one_based_indexing(C, A, B)
    (m >= 0 && n >= 0 && k >= 0) || throw(ArgumentError("negative GEMM dimension"))
    ldc >= max(n, 1) || throw(DimensionMismatch("ldc must be >= n"))
    lda >= max(k, 1) || throw(DimensionMismatch("lda must be >= k"))
    brows, bcols = transpose_b ? (n, k) : (k, n)
    ldb >= max(bcols, 1) ||
        throw(DimensionMismatch(transpose_b ? "ldb must be >= k for NT" : "ldb must be >= n"))
    if m > 0 && n > 0
        _fits(C, m, ldc, n) || throw(DimensionMismatch("C buffer too small"))
    end
    if m > 0 && k > 0
        _fits(A, m, lda, k) || throw(DimensionMismatch("A buffer too small"))
    end
    if n > 0 && k > 0
        _fits(B, brows, ldb, bcols) || throw(DimensionMismatch("B buffer too small"))
    end
    return nothing
end

@inline function _check_syrk(C, ldc, A, lda, n, k)
    Base.require_one_based_indexing(C, A)
    (n >= 0 && k >= 0) || throw(ArgumentError("negative SYRK dimension"))
    ldc >= max(n, 1) || throw(DimensionMismatch("ldc must be >= n"))
    lda >= max(k, 1) || throw(DimensionMismatch("lda must be >= k"))
    if n > 0
        _fits(C, n, ldc, n) || throw(DimensionMismatch("C buffer too small"))
        if k > 0
            _fits(A, n, lda, k) || throw(DimensionMismatch("A buffer too small"))
        end
    end
    return nothing
end

@inline function _check_trsm(L, ldl, X, ldx, n, nrhs)
    Base.require_one_based_indexing(L, X)
    (n >= 0 && nrhs >= 0) || throw(ArgumentError("negative TRSM dimension"))
    ldl >= max(n, 1) || throw(DimensionMismatch("ldl must be >= n"))
    ldx >= max(nrhs, 1) || throw(DimensionMismatch("ldx must be >= nrhs"))
    if n > 0
        _fits(L, n, ldl, n) || throw(DimensionMismatch("L buffer too small"))
        if nrhs > 0
            _fits(X, n, ldx, nrhs) || throw(DimensionMismatch("X buffer too small"))
        end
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
            for j in 1:n
                unsafe_store!(row, zero(T), j)
            end
        else
            for j in 1:n
                unsafe_store!(row, beta * unsafe_load(row, j), j)
            end
        end
    end
    return nothing
end

function _scale_lower!(::Type{T}, C::Ptr{T}, ldc::Int, n::Int, beta::T) where {T}
    beta == one(T) && return nothing
    @inbounds for i in 0:(n - 1)
        row = _padd(C, i * ldc)
        if beta == zero(T)
            for j in 1:(i + 1)
                unsafe_store!(row, zero(T), j)
            end
        else
            for j in 1:(i + 1)
                unsafe_store!(row, beta * unsafe_load(row, j), j)
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Packing (row-major panels)
# ---------------------------------------------------------------------------

function _pack_a!(
    ::Type{T}, ap::Ptr{T}, a::Ptr{T}, lda::Int,
    ic::Int, mc::Int, pc::Int, kc::Int, alpha::T, kcp::Int,
) where {T}
    ir = 0
    while ir < mc
        rows = min(MR, mc - ir)
        base = (ir ÷ MR) * MR * kcp
        for i in 0:(MR - 1)
            dst = _padd(ap, base + i * kcp)
            if i < rows
                src = _padd(a, (ic + ir + i) * lda + pc)
                if alpha == one(T)
                    for kk in 1:kc
                        unsafe_store!(dst, unsafe_load(src, kk), kk)
                    end
                else
                    for kk in 1:kc
                        unsafe_store!(dst, alpha * unsafe_load(src, kk), kk)
                    end
                end
                for kk in (kc + 1):kcp
                    unsafe_store!(dst, zero(T), kk)
                end
            else
                for kk in 1:kcp
                    unsafe_store!(dst, zero(T), kk)
                end
            end
        end
        ir += MR
    end
    return nothing
end

function _pack_b!(
    ::Type{T}, bp::Ptr{T}, b::Ptr{T}, ldb::Int,
    pc::Int, jc::Int, nc::Int, kc::Int, kcp::Int, transpose_b::Bool,
) where {T}
    NR = _nr(T)
    jr = 0
    while jr < nc
        base = (jr ÷ NR) * kcp * NR
        for kk in 0:(kc - 1)
            dst = _padd(bp, base + kk * NR)
            for c in 0:(NR - 1)
                j = jr + c
                v = if j < nc
                    if transpose_b
                        unsafe_load(_padd(b, (jc + j) * ldb + pc + kk))
                    else
                        unsafe_load(_padd(b, (pc + kk) * ldb + jc + j))
                    end
                else
                    zero(T)
                end
                unsafe_store!(dst, v, c + 1)
            end
        end
        for kk in kc:(kcp - 1)
            dst = _padd(bp, base + kk * NR)
            for c in 1:NR
                unsafe_store!(dst, zero(T), c)
            end
        end
        jr += NR
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Register microkernel (MR x (2*VW) tile)
# ---------------------------------------------------------------------------

@inline function _store_row!(
    ::Type{T}, c::Ptr{T}, ldc::Int, i::Int, rows::Int, cols::Int, beta::T,
    row_base::Int, col_base::Int, lower::Bool,
    v0::NTuple{VW,T}, v1::NTuple{VW,T}, ::Val{VW},
) where {T,VW}
    i < rows || return nothing
    NR = 2 * VW
    crow = _padd(c, i * ldc)
    if !lower && cols == NR
        if beta == zero(T)
            _vstore!(Val(VW), crow, v0)
            _vstore!(Val(VW), _padd(crow, VW), v1)
        elseif beta == one(T)
            _vstore!(Val(VW), crow, _vadd(_vload(Val(VW), crow), v0))
            _vstore!(Val(VW), _padd(crow, VW),
                     _vadd(_vload(Val(VW), _padd(crow, VW)), v1))
        else
            _vstore!(Val(VW), crow, _vmuladd(beta, _vload(Val(VW), crow), v0))
            _vstore!(Val(VW), _padd(crow, VW),
                     _vmuladd(beta, _vload(Val(VW), _padd(crow, VW)), v1))
        end
    else
        @inbounds for q in 0:1
            v = q == 0 ? v0 : v1
            for lane in 0:(VW - 1)
                col_local = q * VW + lane
                col_local < cols || continue
                if lower && !(row_base + i >= col_base + col_local)
                    continue
                end
                idx = col_local + 1
                acc = v[lane + 1]
                newv = if beta == zero(T)
                    acc
                elseif beta == one(T)
                    unsafe_load(crow, idx) + acc
                else
                    muladd(beta, unsafe_load(crow, idx), acc)
                end
                unsafe_store!(crow, newv, idx)
            end
        end
    end
    return nothing
end

@inline function _ukernel!(
    ::Type{T}, ap::Ptr{T}, bp::Ptr{T}, c::Ptr{T}, ldc::Int, kcp::Int, beta::T,
    rows::Int, cols::Int, row_base::Int, col_base::Int, lower::Bool,
) where {T}
    VW = _vw(T)
    NR = 2 * VW
    z = _vzero(Val(VW), T)
    c00 = z; c01 = z
    c10 = z; c11 = z
    c20 = z; c21 = z
    c30 = z; c31 = z
    c40 = z; c41 = z
    c50 = z; c51 = z

    k = 0
    while k + KUNROLL <= kcp
        for _ in 0:(KUNROLL - 1)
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
    # kcp is always padded to a multiple of KUNROLL (see _pack_a!/_pack_b!),
    # so there is no scalar remainder loop.

    V = Val(VW)
    _store_row!(T, c, ldc, 0, rows, cols, beta, row_base, col_base, lower, c00, c01, V)
    _store_row!(T, c, ldc, 1, rows, cols, beta, row_base, col_base, lower, c10, c11, V)
    _store_row!(T, c, ldc, 2, rows, cols, beta, row_base, col_base, lower, c20, c21, V)
    _store_row!(T, c, ldc, 3, rows, cols, beta, row_base, col_base, lower, c30, c31, V)
    _store_row!(T, c, ldc, 4, rows, cols, beta, row_base, col_base, lower, c40, c41, V)
    _store_row!(T, c, ldc, 5, rows, cols, beta, row_base, col_base, lower, c50, c51, V)
    return nothing
end

# ---------------------------------------------------------------------------
# GEMM driver (NN and NT)
# ---------------------------------------------------------------------------

function _gemm_worker!(
    ::Type{T}, C::Ptr{T}, ldc::Int, A::Ptr{T}, lda::Int, m::Int,
    jc::Int, nc::Int, pc::Int, kc::Int, kcp::Int, alpha::T, beta::T,
    apbase::Ptr{T}, bp::Ptr{T}, worker::Int, nworkers::Int,
) where {T}
    ap = _padd(apbase, worker * MC * _kcp(T))
    NR = _nr(T)
    nic = cld(m, MC)
    block = worker
    while block < nic
        ic = block * MC
        mc = min(MC, m - ic)
        _pack_a!(T, ap, A, lda, ic, mc, pc, kc, alpha, kcp)
        ir = 0
        while ir < mc
            rows = min(MR, mc - ir)
            jr = 0
            while jr < nc
                cols = min(NR, nc - jr)
                absrow = ic + ir
                abscol = jc + jr
                cptr = _padd(C, absrow * ldc + abscol)
                apptr = _padd(ap, (ir ÷ MR) * MR * kcp)
                bpptr = _padd(bp, (jr ÷ NR) * NR * kcp)
                beff = pc == 0 ? beta : one(T)
                _ukernel!(T, apptr, bpptr, cptr, ldc, kcp, beff, rows,
                          cols, absrow, abscol, false)
                jr += NR
            end
            ir += MR
        end
        block += nworkers
    end
    return nothing
end

function _gemm_ptr!(
    ::Type{T}, C::Ptr{T}, ldc::Int, A::Ptr{T}, lda::Int, B::Ptr{T}, ldb::Int,
    m::Int, n::Int, k::Int, alpha::T, beta::T, apbase::Ptr{T}, bpbase::Ptr{T},
    transpose_b::Bool, nt::Int,
) where {T}
    if m == 0 || n == 0
        return nothing
    end
    if k == 0 || alpha == zero(T)
        _scale_full!(T, C, ldc, m, n, beta)
        return nothing
    end
    ntm = min(nt, cld(m, MC))
    jc = 0
    while jc < n
        nc = min(NC, n - jc)
        pc = 0
        while pc < k
            kc = min(KC, k - pc)
            kcp = cld(kc, KUNROLL) * KUNROLL
            _pack_b!(T, bpbase, B, ldb, pc, jc, nc, kc, kcp, transpose_b)
            # Workers split MC-row blocks; never spawn more than there are.
            if ntm <= 1
                _gemm_worker!(T, C, ldc, A, lda, m, jc, nc, pc, kc, kcp,
                              alpha, beta, apbase, bpbase, 0, 1)
            else
                @sync for t in 0:(ntm - 1)
                    Threads.@spawn _gemm_worker!(
                        T, C, ldc, A, lda, m, jc, nc, pc, kc, kcp,
                        alpha, beta, apbase, bpbase, t, ntm,
                    )
                end
            end
            pc += KC
        end
        jc += NC
    end
    return nothing
end

# alpha convention (all paths, both languages): alpha scales A's elements
# before the dot product, like the packed SIMD path, and products accumulate
# with `muladd` as the SIMD kernel does. Paths still differ in summation order
# (and TRSM's blocked vs. unblocked updates), so results agree up to rounding.
function _gemm_generic_rows!(
    ::Type{T}, C::AbstractVector{T}, ldc::Int, A::AbstractVector{T}, lda::Int,
    B::AbstractVector{T}, ldb::Int, m::Int, n::Int, k::Int, alpha::T, beta::T,
    transpose_b::Bool, worker::Int, nworkers::Int,
) where {T}
    i = worker
    @inbounds while i < m
        for j in 0:(n - 1)
            s = zero(T)
            for q in 0:(k - 1)
                av = A[i * lda + q + 1]
                bv = transpose_b ? B[j * ldb + q + 1] : B[q * ldb + j + 1]
                s = muladd(alpha * av, bv, s)   # fused like the SIMD kernel
            end
            idx = i * ldc + j + 1
            C[idx] = iszero(beta) ? s : muladd(beta, C[idx], s)
        end
        i += nworkers
    end
    return nothing
end

function _gemm_generic!(
    ::Type{T}, C::AbstractVector{T}, ldc::Int, A::AbstractVector{T}, lda::Int,
    B::AbstractVector{T}, ldb::Int, m::Int, n::Int, k::Int, alpha::T, beta::T,
    transpose_b::Bool, nt::Int,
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
                            transpose_b, 0, 1)
    else
        @sync for t in 0:(nt - 1)
            Threads.@spawn _gemm_generic_rows!(
                T, C, ldc, A, lda, B, ldb, m, n, k, alpha, beta,
                transpose_b, t, nt,
            )
        end
    end
    return nothing
end

function gemm_nn!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer, A::AbstractVector{T},
    lda::Integer, B::AbstractVector{T}, ldb::Integer, m::Integer, n::Integer,
    k::Integer, alpha=one(T), beta=zero(T); threads::Integer=1,
) where {T}
    mi, ni, ki = Int(m), Int(n), Int(k)
    lci, lai, lbi = Int(ldc), Int(lda), Int(ldb)
    _check_gemm(C, lci, A, lai, B, lbi, mi, ni, ki, false)
    a = T(alpha); b = T(beta)
    nt = _resolve_threads(ws, threads)
    if !_use_simd(T, C, A, B)
        _gemm_generic!(T, C, lci, A, lai, B, lbi, mi, ni, ki, a, b, false, nt)
        return C
    end
    GC.@preserve C A B ws begin
        _gemm_ptr!(T, pointer(C), lci, pointer(A), lai, pointer(B), lbi,
                   mi, ni, ki, a, b, pointer(ws.a), pointer(ws.b), false, nt)
    end
    return C
end

function gemm_nt!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer, A::AbstractVector{T},
    lda::Integer, B::AbstractVector{T}, ldb::Integer, m::Integer, n::Integer,
    k::Integer, alpha=one(T), beta=zero(T); threads::Integer=1,
) where {T}
    mi, ni, ki = Int(m), Int(n), Int(k)
    lci, lai, lbi = Int(ldc), Int(lda), Int(ldb)
    _check_gemm(C, lci, A, lai, B, lbi, mi, ni, ki, true)
    a = T(alpha); b = T(beta)
    nt = _resolve_threads(ws, threads)
    if !_use_simd(T, C, A, B)
        _gemm_generic!(T, C, lci, A, lai, B, lbi, mi, ni, ki, a, b, true, nt)
        return C
    end
    GC.@preserve C A B ws begin
        _gemm_ptr!(T, pointer(C), lci, pointer(A), lai, pointer(B), lbi,
                   mi, ni, ki, a, b, pointer(ws.a), pointer(ws.b), true, nt)
    end
    return C
end

# ---------------------------------------------------------------------------
# SYRK lower
# ---------------------------------------------------------------------------

function _syrk_worker!(
    ::Type{T}, C::Ptr{T}, ldc::Int, A::Ptr{T}, lda::Int, n::Int,
    jc::Int, jmax::Int, pc::Int, kc::Int, kcp::Int, alpha::T, beta::T,
    apbase::Ptr{T}, bp::Ptr{T}, worker::Int, nworkers::Int,
) where {T}
    ap = _padd(apbase, worker * MC * _kcp(T))
    NR = _nr(T)
    nic = cld(n - jc, SB)
    block = worker
    while block < nic
        ic = jc + block * SB
        mc = min(SB, n - ic)
        _pack_a!(T, ap, A, lda, ic, mc, pc, kc, alpha, kcp)
        ir = 0
        while ir < mc
            rows = min(MR, mc - ir)
            jr = 0
            while jr < jmax
                cols = min(NR, jmax - jr)
                absrow = ic + ir
                abscol = jc + jr
                cptr = _padd(C, absrow * ldc + abscol)
                apptr = _padd(ap, (ir ÷ MR) * MR * kcp)
                bpptr = _padd(bp, (jr ÷ NR) * NR * kcp)
                beff = pc == 0 ? beta : one(T)
                _ukernel!(T, apptr, bpptr, cptr, ldc, kcp, beff, rows,
                          cols, absrow, abscol, ic == jc)
                jr += NR
            end
            ir += MR
        end
        block += nworkers
    end
    return nothing
end

function _syrk_lower_ptr!(
    ::Type{T}, C::Ptr{T}, ldc::Int, A::Ptr{T}, lda::Int, n::Int, k::Int,
    alpha::T, beta::T, apbase::Ptr{T}, bpbase::Ptr{T}, nt::Int,
) where {T}
    n == 0 && return nothing
    if k == 0 || alpha == zero(T)
        _scale_lower!(T, C, ldc, n, beta)
        return nothing
    end
    jc = 0
    while jc < n
        jmax = min(SB, n - jc)
        pc = 0
        while pc < k
            kc = min(KC, k - pc)
            kcp = cld(kc, KUNROLL) * KUNROLL
            _pack_b!(T, bpbase, A, lda, pc, jc, jmax, kc, kcp, true)
            # Workers split the SB-row blocks at or below jc.
            ntj = min(nt, cld(n - jc, SB))
            if ntj <= 1
                _syrk_worker!(T, C, ldc, A, lda, n, jc, jmax, pc, kc, kcp,
                              alpha, beta, apbase, bpbase, 0, 1)
            else
                @sync for t in 0:(ntj - 1)
                    Threads.@spawn _syrk_worker!(
                        T, C, ldc, A, lda, n, jc, jmax, pc, kc, kcp,
                        alpha, beta, apbase, bpbase, t, ntj,
                    )
                end
            end
            pc += KC
        end
        jc += SB
    end
    return nothing
end

function _syrk_generic_rows!(
    ::Type{T}, C::AbstractVector{T}, ldc::Int, A::AbstractVector{T}, lda::Int,
    n::Int, k::Int, alpha::T, beta::T, worker::Int, nworkers::Int,
) where {T}
    i = worker
    @inbounds while i < n
        for j in 0:i
            s = zero(T)
            for q in 0:(k - 1)
                s = muladd(alpha * A[i * lda + q + 1], A[j * lda + q + 1], s)
            end
            idx = i * ldc + j + 1
            C[idx] = iszero(beta) ? s : muladd(beta, C[idx], s)
        end
        i += nworkers
    end
    return nothing
end

function _syrk_generic!(
    ::Type{T}, C::AbstractVector{T}, ldc::Int, A::AbstractVector{T}, lda::Int,
    n::Int, k::Int, alpha::T, beta::T, nt::Int,
) where {T}
    n == 0 && return nothing
    if k == 0 || iszero(alpha)
        @inbounds for i in 0:(n - 1), j in 0:i
            idx = i * ldc + j + 1
            C[idx] = iszero(beta) ? zero(T) : beta * C[idx]
        end
        return nothing
    end
    nt = _threadsafe_writes(C) ? min(nt, n) : 1
    if nt <= 1
        _syrk_generic_rows!(T, C, ldc, A, lda, n, k, alpha, beta, 0, 1)
    else
        @sync for t in 0:(nt - 1)
            Threads.@spawn _syrk_generic_rows!(
                T, C, ldc, A, lda, n, k, alpha, beta, t, nt,
            )
        end
    end
    return nothing
end

function syrk_lower!(
    ws::Workspace{T}, C::AbstractVector{T}, ldc::Integer, A::AbstractVector{T},
    lda::Integer, n::Integer, k::Integer, alpha=one(T), beta=zero(T);
    threads::Integer=1,
) where {T}
    ni, ki = Int(n), Int(k)
    lci, lai = Int(ldc), Int(lda)
    _check_syrk(C, lci, A, lai, ni, ki)
    a = T(alpha); b = T(beta)
    nt = _resolve_threads(ws, threads)
    if !_use_simd(T, C, A)
        _syrk_generic!(T, C, lci, A, lai, ni, ki, a, b, nt)
        return C
    end
    GC.@preserve C A ws begin
        _syrk_lower_ptr!(T, pointer(C), lci, pointer(A), lai, ni, ki, a, b,
                        pointer(ws.a), pointer(ws.b), nt)
    end
    return C
end

function _trsm_lower_block!(
    ::Type{T}, L::Ptr{T}, ldl::Int, X::Ptr{T}, ldx::Int,
    r0::Int, jb::Int, nrhs::Int,
) where {T}
    @inbounds for i in 0:(jb - 1)
        r = r0 + i
        xrow = _padd(X, r * ldx)
        for j in 0:(i - 1)
            coeff = unsafe_load(_padd(L, r * ldl + r0 + j))
            yrow = _padd(X, (r0 + j) * ldx)
            for c in 1:nrhs
                unsafe_store!(xrow, unsafe_load(xrow, c) - coeff * unsafe_load(yrow, c), c)
            end
        end
        # Divide (not multiply by inv(d)): inv of a subnormal diagonal overflows.
        d = unsafe_load(_padd(L, r * ldl + r))
        for c in 1:nrhs
            unsafe_store!(xrow, unsafe_load(xrow, c) / d, c)
        end
    end
    return nothing
end

function _trsm_upper_block!(
    ::Type{T}, U::Ptr{T}, ldu::Int, X::Ptr{T}, ldx::Int,
    r0::Int, jb::Int, nrhs::Int,
) where {T}
    @inbounds for i in (jb - 1):-1:0
        r = r0 + i
        xrow = _padd(X, r * ldx)
        for j in (i + 1):(jb - 1)
            coeff = unsafe_load(_padd(U, r * ldu + r0 + j))
            yrow = _padd(X, (r0 + j) * ldx)
            for c in 1:nrhs
                unsafe_store!(xrow, unsafe_load(xrow, c) - coeff * unsafe_load(yrow, c), c)
            end
        end
        d = unsafe_load(_padd(U, r * ldu + r))
        for c in 1:nrhs
            unsafe_store!(xrow, unsafe_load(xrow, c) / d, c)
        end
    end
    return nothing
end

function _trsm_generic!(
    ::Type{T}, L::AbstractVector{T}, ldl::Int, X::AbstractVector{T},
    ldx::Int, n::Int, nrhs::Int, alpha::T, upper::Bool,
) where {T}
    (n == 0 || nrhs == 0) && return nothing
    if iszero(alpha)
        @inbounds for i in 0:(n - 1), c in 0:(nrhs - 1)
            X[i * ldx + c + 1] = zero(T)
        end
        return nothing
    end
    if alpha != one(T)
        @inbounds for i in 0:(n - 1), c in 0:(nrhs - 1)
            X[i * ldx + c + 1] = alpha * X[i * ldx + c + 1]
        end
    end
    @inbounds for c in 0:(nrhs - 1)
        if !upper
            for i in 0:(n - 1)
                s = X[i * ldx + c + 1]
                for j in 0:(i - 1)
                    s -= L[i * ldl + j + 1] * X[j * ldx + c + 1]
                end
                X[i * ldx + c + 1] = s / L[i * ldl + i + 1]
            end
        else
            for i in (n - 1):-1:0
                s = X[i * ldx + c + 1]
                for j in (i + 1):(n - 1)
                    s -= L[i * ldl + j + 1] * X[j * ldx + c + 1]
                end
                X[i * ldx + c + 1] = s / L[i * ldl + i + 1]
            end
        end
    end
    return nothing
end

function trsm_lower!(
    ws::Workspace{T}, L::AbstractVector{T}, ldl::Integer, X::AbstractVector{T},
    ldx::Integer, n::Integer, nrhs::Integer, alpha=one(T);
    threads::Integer=1,
) where {T}
    ni, ci = Int(n), Int(nrhs)
    lli, lxi = Int(ldl), Int(ldx)
    _check_trsm(L, lli, X, lxi, ni, ci)
    nt = _resolve_threads(ws, threads)
    (ni == 0 || ci == 0) && return X
    a = T(alpha)
    if !_use_simd(T, L, X)
        _trsm_generic!(T, L, lli, X, lxi, ni, ci, a, false)
        return X
    end
    GC.@preserve L X ws begin
        xp = pointer(X)
        if iszero(a)
            @inbounds for i in 0:(ni - 1)
                row = _padd(xp, i * lxi)
                for c in 1:ci
                    unsafe_store!(row, zero(T), c)
                end
            end
            return X
        end
        if a != one(T)
            @inbounds for i in 0:(ni - 1)
                row = _padd(xp, i * lxi)
                for c in 1:ci
                    unsafe_store!(row, a * unsafe_load(row, c), c)
                end
            end
        end
        lp = pointer(L)
        ap = pointer(ws.a); bp = pointer(ws.b)
        j0 = 0
        while j0 < ni
            jb = min(NB_TRSM, ni - j0)
            _trsm_lower_block!(T, lp, lli, xp, lxi, j0, jb, ci)
            k0 = j0 + jb
            if k0 < ni
                _gemm_ptr!(T, _padd(xp, k0 * lxi), lxi,
                           _padd(lp, k0 * lli + j0), lli,
                           _padd(xp, j0 * lxi), lxi,
                           ni - k0, ci, jb, -one(T), one(T), ap, bp, false, nt)
            end
            j0 += jb
        end
    end
    return X
end

function trsm_upper!(
    ws::Workspace{T}, U::AbstractVector{T}, ldu::Integer, X::AbstractVector{T},
    ldx::Integer, n::Integer, nrhs::Integer, alpha=one(T);
    threads::Integer=1,
) where {T}
    ni, ci = Int(n), Int(nrhs)
    lui, lxi = Int(ldu), Int(ldx)
    _check_trsm(U, lui, X, lxi, ni, ci)
    nt = _resolve_threads(ws, threads)
    (ni == 0 || ci == 0) && return X
    a = T(alpha)
    if !_use_simd(T, U, X)
        _trsm_generic!(T, U, lui, X, lxi, ni, ci, a, true)
        return X
    end
    GC.@preserve U X ws begin
        xp = pointer(X)
        if iszero(a)
            @inbounds for i in 0:(ni - 1)
                row = _padd(xp, i * lxi)
                for c in 1:ci
                    unsafe_store!(row, zero(T), c)
                end
            end
            return X
        end
        if a != one(T)
            @inbounds for i in 0:(ni - 1)
                row = _padd(xp, i * lxi)
                for c in 1:ci
                    unsafe_store!(row, a * unsafe_load(row, c), c)
                end
            end
        end
        up = pointer(U)
        ap = pointer(ws.a); bp = pointer(ws.b)
        j2 = ni
        while j2 > 0
            j0 = max(0, j2 - NB_TRSM)
            jb = j2 - j0
            _trsm_upper_block!(T, up, lui, xp, lxi, j0, jb, ci)
            if j0 > 0
                _gemm_ptr!(T, xp, lxi, _padd(up, j0), lui,
                           _padd(xp, j0 * lxi), lxi, j0, ci, jb,
                           -one(T), one(T), ap, bp, false, nt)
            end
            j2 = j0
        end
    end
    return X
end

end # module JuliaBlas3
