# Dense/front kernel adapters layered on Jabr's own kernels.
const BlasFloat = Union{Float32,Float64,ComplexF32,ComplexF64}
@inline _use_host_blas(::Type{T}) where {T} = false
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
@inline _syrk!(C::AbstractMatrix, A::AbstractMatrix, α, β) = _generic_syrk!(C, A, α, β)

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
@inline _herk!(C::AbstractMatrix, A::AbstractMatrix, α, β) = _generic_herk!(C, A, α, β)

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
    X::AbstractMatrix, Ld::AbstractMatrix; unit_diag::Bool=false
)
    return _rdiv_upper_adj!(X, Ld; unit_diag=unit_diag)
end
function _jul_gemm_nt!(α, A::AbstractMatrix, B::AbstractMatrix, β, C::AbstractMatrix)
    m, n = size(C)
    k = size(A, 2)
    T = eltype(C)
    @inbounds for j in 1:n, i in 1:m
        s = zero(T)
        @simd for l in 1:k
            s += A[i, l] * conj(B[j, l])
        end
        C[i, j] = iszero(β) ? α * s : α * s + β * C[i, j]
    end
    return C
end
_jul_nb_chol(::Type{T}, n::Int=0) where {T} = min(64, max(1, n))
_jul_nb_lu(::Type{T}, n::Int=0) where {T} = min(128, max(1, n))
_jul_nb_qr(::Type{T}, m::Int=0, n::Int=0) where {T} = min(32, max(1, min(m, n)))

# Minimal dense diagonal wrapper used by structured updates; uses explicit
# loops so no LinearAlgebra dependency is required.
struct Diagonal{T,V<:AbstractVector{T}}
    diag::V
end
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
            old = C isa AbstractVector ? C[i] : C[i, j]
            v = iszero(β) ? α * s : α * s + β * old
            if C isa AbstractVector
                C[i] = v
            else
                C[i, j] = v
            end
        end
    end
    return C
end
