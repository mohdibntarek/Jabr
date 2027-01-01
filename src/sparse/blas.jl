# Dense/front kernel adapters layered on Jabr's own kernels.
const BlasFloat = Union{Float32,Float64,ComplexF32,ComplexF64}
@inline _padd(p::Ptr{T}, n::Integer) where {T} = Ptr{T}(UInt(p) + UInt(n) * UInt(sizeof(T)))
@inline function _sdot(x::AbstractVector, y::AbstractVector)
    T = promote_type(eltype(x), eltype(y))
    s = zero(T)
    @inbounds @simd for i in eachindex(x, y)
        s += conj(x[i]) * y[i]
    end
    return s
end
# BLAS-3 fast paths are taken for standard BLAS scalar types, but every
# adapter routes to Jabr's own kernels (never the host BLAS/LAPACK).
@inline _use_host_blas(::Type{T}) where {T} = T <: BlasFloat
@inline _use_host_blas_active(::Type{T}) where {T} = false
@inline _zig_blas_active(::Type{T}) where {T} = false
@inline _zcm(X::AbstractMatrix) = false
@inline _effective_blas_backend(::Type{T}) where {T} = :native
@inline _effective_dense_backend(::Type{T}) where {T} = :native
@inline _jl_native_simd() = false
@inline _julia_blas_threads() = 1

const _JULIA_BLAS_SINGLE = Ref(false)
const _BLAS_THREAD_LOCK = ReentrantLock()
function _with_single_blas(f::F) where {F}
    lock(_BLAS_THREAD_LOCK)
    try
        old = BLAS.get_num_threads()
        BLAS.set_num_threads(1)
        try
            return f()
        finally
            BLAS.set_num_threads(old)
        end
    finally
        unlock(_BLAS_THREAD_LOCK)
    end
end
function _with_blas(f::F, single::Bool) where {F}
    prev = _JULIA_BLAS_SINGLE[]
    _JULIA_BLAS_SINGLE[] = single
    try
        return single ? _with_single_blas(f) : f()
    finally
        _JULIA_BLAS_SINGLE[] = prev
    end
end
_super_blas_single(mode::Symbol) = mode != :multi
_dense_blas_single(mode::Symbol) = mode == :single
@inline function _blas_single_work(mode::Symbol, work::Float64, threshold::Float64)
    mode === :multi && return false
    mode === :single && return true
    return work < threshold
end

# Level-2/3 wrappers used by dense-front kernels.
function _generic_symv!(y::AbstractVector, A::AbstractMatrix, x::AbstractVector, α, β)
    n = size(A, 1)
    T = eltype(A)
    @inbounds for i in 1:n
        s = zero(T)
        @simd for j in 1:(i - 1)
            s += A[i, j] * x[j]
        end
        s += A[i, i] * x[i]
        @simd for j in (i + 1):n
            s += A[j, i] * x[j]
        end
        y[i] = iszero(β) ? α * s : α * s + β * y[i]
    end
    return y
end
@inline _symv!(y::AbstractVector, A::AbstractMatrix, x::AbstractVector, α, β) =
    _generic_symv!(y, A, x, α, β)

function _generic_syr2k!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, α, β)
    n = size(C, 1)
    k = size(A, 2)
    T = eltype(C)
    @inbounds for j in 1:n, i in j:n
        s = zero(T)
        @simd for l in 1:k
            s += A[i, l] * B[j, l] + B[i, l] * A[j, l]
        end
        C[i, j] = iszero(β) ? α * s : α * s + β * C[i, j]
    end
    return C
end
@inline _syr2k!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, α, β) =
    _generic_syr2k!(C, A, B, α, β)

function _generic_syrk!(C::AbstractMatrix, A::AbstractMatrix, α, β)
    n = size(C, 1)
    k = size(A, 2)
    T = eltype(C)
    @inbounds for j in 1:n, i in j:n
        s = zero(T)
        @simd for l in 1:k
            s += A[i, l] * A[j, l]
        end
        C[i, j] = iszero(β) ? α * s : α * s + β * C[i, j]
    end
    return C
end
function _syrk!(C::AbstractMatrix, A::AbstractMatrix, α, β)
    if eltype(C) === eltype(A)
        try
            syrk!(C, A, α, β; uplo=:L, trans=:N)
            return C
        catch
        end
    end
    return _generic_syrk!(C, A, α, β)
end

function _generic_herk!(C::AbstractMatrix, A::AbstractMatrix, α, β)
    n = size(C, 1)
    k = size(A, 2)
    T = eltype(C)
    @inbounds for j in 1:n, i in j:n
        s = zero(T)
        @simd for l in 1:k
            s += A[i, l] * conj(A[j, l])
        end
        C[i, j] = iszero(β) ? α * s : α * s + β * C[i, j]
    end
    return C
end
function _herk!(C::AbstractMatrix, A::AbstractMatrix, α, β)
    if eltype(C) === eltype(A) && isreal(α) && isreal(β)
        try
            herk!(C, A, real(α), real(β); uplo=:L, trans=:N)
            return C
        catch
        end
    end
    return _generic_herk!(C, A, α, β)
end

function _jul_syrk_lower!(α, A::AbstractMatrix{T}, β, C::AbstractMatrix{T}) where {T}
    if T <: BlasFloat
        try
            if T <: Complex
                (isreal(α) && isreal(β)) || return _generic_herk!(C, A, α, β)
                herk!(C, A, real(T(α)), real(T(β)); uplo=:L, trans=:N)
            else
                syrk!(C, A, T(α), T(β); uplo=:L, trans=:N)
            end
            return C
        catch
        end
    end
    return T <: Complex ? _generic_herk!(C, A, α, β) : _generic_syrk!(C, A, α, β)
end

# Simple right/left triangular solve helpers used by dense fronts.
function _rdiv_upper_adj!(X::AbstractMatrix, Ld::AbstractMatrix; unit_diag::Bool=false)
    m, w = size(X)
    @inbounds for i in 1:m
        for j in 1:w
            s = conj(X[i, j])
            @simd for k in 1:(j - 1)
                s -= Ld[j, k] * conj(X[i, k])
            end
            if unit_diag
                X[i, j] = conj(s)
            else
                X[i, j] = conj(s / Ld[j, j])
            end
        end
    end
    return X
end
function _jul_trsm_right_lower_trans!(
    X::AbstractMatrix{T}, Ld::AbstractMatrix{T}; unit_diag::Bool=false
) where {T}
    (size(X, 1) == 0 || size(X, 2) == 0) && return X
    try
        trsm!(
            Ld, X; side=:R, uplo=:L, transa=T <: Complex ? :C : :T, diag=unit_diag ? :U : :N
        )
        return X
    catch
    end
    return _rdiv_upper_adj!(X, Ld; unit_diag=unit_diag)
end
function _jul_gemm_nt!(
    α, A::AbstractMatrix{T}, B::AbstractMatrix{T}, β, C::AbstractMatrix{T}
) where {T}
    try
        gemm!(C, A, adjoint(B), α, β)
        return C
    catch
    end
    return _generic_mul!(C, A, adjoint(B), α, β)
end
@inline function _jul_nb_chol(::Type{T}, n::Int=0) where {T}
    if T === Float64
        return n <= 256 ? 48 : 96
    elseif T === Float32
        return n <= 128 ? 48 : (n <= 512 ? 64 : 48)
    end
    return 64
end
@inline function _jul_nb_lu(::Type{T}, n::Int=0) where {T}
    n <= 768 && return max(1, n)
    return T === Float32 ? 256 : 384
end
@inline function _jul_nb_qr(::Type{T}, m::Int=0, n::Int=0) where {T}
    k = min(m, n)
    k == 0 && (k = max(m, n))
    k == 0 && return 32
    if T === Float64
        return k <= 384 ? 16 : (k <= 768 ? 24 : 32)
    elseif T === Float32
        return k <= 768 ? 32 : 64
    end
    return 32
end

function _jul_chol_panel!(
    A::AbstractMatrix{T}, j::Int, b::Int, check::Bool, leaf::Int
) where {T}
    if b <= leaf
        _generic_chol_lower!(view(A, j:(j + b - 1), j:(j + b - 1)), check)
        return nothing
    end
    b1 = b >> 1
    b2 = b - b1
    _jul_chol_panel!(A, j, b1, check, leaf)
    L11 = view(A, j:(j + b1 - 1), j:(j + b1 - 1))
    L21 = view(A, (j + b1):(j + b - 1), j:(j + b1 - 1))
    _jul_trsm_right_lower_trans!(L21, L11)
    A22 = view(A, (j + b1):(j + b - 1), (j + b1):(j + b - 1))
    _jul_syrk_lower!(-one(T), L21, one(T), A22)
    _jul_chol_panel!(A, j + b1, b2, check, leaf)
    return nothing
end

function _jul_chol_lower!(A::AbstractMatrix{T}, check::Bool) where {T}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("matrix must be square"))
    n == 0 && return A
    if n <= 16
        return _generic_chol_lower!(A, check)
    end
    bs = _jul_nb_chol(T, n)
    j = 1
    @inbounds while j <= n
        jb = min(bs, n - j + 1)
        j2 = j + jb - 1
        _jul_chol_panel!(A, j, jb, check, 16)
        if j2 < n
            L11 = view(A, j:j2, j:j2)
            L21 = view(A, (j2 + 1):n, j:j2)
            _jul_trsm_right_lower_trans!(L21, L11)
            A22 = view(A, (j2 + 1):n, (j2 + 1):n)
            _jul_syrk_lower!(-one(T), L21, one(T), A22)
        end
        j += jb
    end
    return A
end

# Minimal dense diagonal wrapper used by structured updates; uses explicit
# loops so no LinearAlgebra dependency is required.
struct Diagonal{T,V<:AbstractVector{T}}
    diag::V
end
Diagonal(A::AbstractMatrix) = Diagonal(diag(A))
Base.size(D::Diagonal) = (length(D.diag), length(D.diag))
function Base.getindex(D::Diagonal, i::Integer, j::Integer)
    return i == j ? D.diag[i] : zero(eltype(D.diag))
end
diag(A::AbstractMatrix) = [A[i, i] for i in 1:min(size(A, 1), size(A, 2))]
function Base.:*(A::AbstractMatrix, D::Diagonal)
    m, n = size(A)
    n == length(D.diag) || throw(DimensionMismatch())
    B = similar(A)
    @inbounds for j in 1:n, i in 1:m
        B[i, j] = A[i, j] * D.diag[j]
    end
    return B
end
function Base.:*(D::Diagonal, A::AbstractMatrix)
    m, n = size(A)
    m == length(D.diag) || throw(DimensionMismatch())
    B = similar(A)
    @inbounds for j in 1:n, i in 1:m
        B[i, j] = D.diag[i] * A[i, j]
    end
    return B
end
function Base.:\(D::Diagonal, b::AbstractVecOrMat)
    out = copy(b)
    return ldiv!(D, out)
end
function ldiv!(D::Diagonal, out::AbstractVecOrMat)
    @inbounds for i in 1:length(D.diag)
        d = D.diag[i]
        iszero(d) && throw(SingularException(i))
        if out isa AbstractVector
            out[i] /= d
        else
            for j in axes(out, 2)
                out[i, j] /= d
            end
        end
    end
    return out
end
function _rdiv_upper!(X::AbstractMatrix, U::AbstractMatrix)
    m, n = size(X)
    @inbounds for k in 1:m
        for j in 1:n
            s = X[k, j]
            for l in 1:(j - 1)
                s -= X[k, l] * U[l, j]
            end
            X[k, j] = s / U[j, j]
        end
    end
    return X
end
function _qr_lapack_geqrf!(A::AbstractMatrix{T}, tau::AbstractVector{T}, work) where {T}
    _blocked_qr!(A, tau, _jul_nb_qr(T, size(A, 1), size(A, 2)))
    return nothing
end
function _qr_lapack_ormqr!(
    A::AbstractMatrix, tau::AbstractVector, C::AbstractMatrix, work=nothing
)
    m, k = size(A)
    n = size(C, 2)
    @inbounds for j in 1:k
        t = tau[j]
        iszero(t) && continue
        for c in 1:n
            s = C[j, c]
            for i in (j + 1):m
                s += conj(A[i, j]) * C[i, c]
            end
            s *= t
            C[j, c] -= s
            for i in (j + 1):m
                C[i, c] -= A[i, j] * s
            end
        end
    end
    return C
end

const _DENSE_BACKEND_ZIG_COMPILED = false

function _resolve_blas(blas)
    if blas === :auto
        return :auto
    elseif blas === :multi || blas === :all || blas === :on || blas === true
        return :multi
    elseif blas === :single ||
        blas === :one ||
        blas === :off ||
        blas === :none ||
        blas === false
        return :single
    end
    return throw(
        ArgumentError("unknown blas option $(repr(blas)); use :auto, :single, or :multi")
    )
end

function _smul!(C, A, B, α=one(eltype(C)), β=zero(eltype(C)))
    if C isa AbstractMatrix && A isa AbstractMatrix && B isa AbstractMatrix
        try
            gemm!(C, A, B, α, β)
            return C
        catch
            # views with vector adjoints or other wrappers fall back
        end
    end
    _generic_mul!(C, A, B, α, β)
    return C
end
function _generic_mul!(C, A, B, α, β)
    if C isa AbstractVector ||
        B isa AbstractVector ||
        A isa AbstractMatrix && size(A, 1) == 1 && B isa AbstractMatrix && size(C, 1) == 1
        # route through generic indexing using small helper below
    end
    T = eltype(C)
    m, n = C isa AbstractVector ? (length(C), 1) : size(C)
    if B isa AbstractVector
        nn = 1
        k = length(B)
    else
        nn = size(B, 2)
        k = size(B, 1)
    end
    @inbounds for j in 1:nn
        for i in 1:m
            s = zero(T)
            for l in 1:k
                a = if C isa AbstractMatrix && A isa AbstractMatrix
                    A[i, l]
                else
                    getindex(A, i, l)
                end
                b = B isa AbstractVector ? B[l] : B[l, j]
                s += a * b
            end
            # β == 0 must not read `C` (BLAS semantics): it may be
            # uninitialized, which for non-isbits scalars (`BigFloat`) is an
            # undefined reference.
            v = if iszero(β)
                α * s
            else
                α * s + β * (C isa AbstractVector ? C[i] : C[i, j])
            end
            if C isa AbstractVector
                C[i] = v
            else
                C[i, j] = v
            end
        end
    end
    return C
end
