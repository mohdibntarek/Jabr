# Jabr's own lazy matrix views (no LinearAlgebra dependency).
#
# These mirror the LinearAlgebra wrappers that BLAS-level operations need and
# are recognized by `Jabr.mul!`, `lmul!`, `rmul!`, `ldiv!`, `rdiv!`, `*`, `\`,
# `/` and the BLAS-named sugar, which map them onto the kernels without
# copying:
#
#   conjview(A)                      elementwise conjugate
#   adjoint(A) / A'                  conjugate transpose of a layout matrix
#   lower(A), upper(A)               triangular part (TriangularView)
#   unitlower(A), unitupper(A)       ... with an implicit unit diagonal
#   symmetric(A, uplo=:U)            symmetric matrix from one triangle
#   hermitian(A, uplo=:U)            Hermitian matrix from one triangle
#
# With LinearAlgebra loaded, its `Transpose`, `Adjoint`, `LowerTriangular`,
# `UpperTriangular`, `UnitLowerTriangular`, `UnitUpperTriangular`, `Symmetric`
# and `Hermitian` wrappers are accepted the same way (package extension).

"""
    ConjView(A) <: AbstractMatrix

Lazy elementwise conjugate of `A` (see [`conjview`](@ref)).
"""
struct ConjView{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    parent::M
end

"""
    conjview(A) -> ConjView

Lazy elementwise conjugate of `A`; `conjview(conjview(A)) === A`. For real
element types this is `A` itself.
"""
conjview(A::AbstractMatrix{T}) where {T} = T <: Real ? A : ConjView{T,typeof(A)}(A)
conjview(A::ConjView) = A.parent

Base.parent(A::ConjView) = A.parent
Base.size(A::ConjView) = size(A.parent)
Base.@propagate_inbounds Base.getindex(A::ConjView, i::Int, j::Int) = conj(A.parent[i, j])
Base.IndexStyle(::Type{<:ConjView}) = IndexCartesian()
Base.transpose(A::ConjView) = conjview(transpose(A.parent))
Base.adjoint(A::ConjView) = transpose(A.parent)
Base.copy(A::ConjView) = conj.(copy(A.parent))
Base.similar(A::ConjView, ::Type{S}, dims::Dims) where {S} = similar(A.parent, S, dims)

# Conjugate transpose of a layout matrix: the flipped layout, conjugated for
# complex element types (all zero-copy).
Base.adjoint(A::AbstractLayoutMatrix{T}) where {T<:Real} = transpose(A)
Base.adjoint(A::AbstractLayoutMatrix{T}) where {T<:Number} = conjview(transpose(A))

"""
    TriangularView(A, uplo::Symbol, unit::Bool=false) <: AbstractMatrix

Lazy triangular part of the square matrix `A`: the lower (`uplo = :L`) or
upper (`:U`) triangle, with ones on the diagonal when `unit`. Prefer the
constructors [`lower`](@ref), [`upper`](@ref), [`unitlower`](@ref) and
[`unitupper`](@ref).
"""
struct TriangularView{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    parent::M
    upper::Bool
    unit::Bool
    function TriangularView{T,M}(
        A::M, upper::Bool, unit::Bool
    ) where {T,M<:AbstractMatrix{T}}
        Base.require_one_based_indexing(A)
        size(A, 1) == size(A, 2) || throw(
            DimensionMismatch("triangular view needs a square matrix, got $(size(A))")
        )
        return new{T,M}(A, upper, unit)
    end
end
function TriangularView(A::AbstractMatrix{T}, uplo::Symbol, unit::Bool=false) where {T}
    return TriangularView{T,typeof(A)}(A, _uplo_upper(uplo), unit)
end

@inline function _uplo_upper(u)
    (u === :U || u === :u || u === :upper || u === 'U' || u === 'u') && return true
    (u === :L || u === :l || u === :lower || u === 'L' || u === 'l') && return false
    throw(ArgumentError("uplo must be :L or :U, got $(repr(u))"))
end

"""
    lower(A) -> TriangularView

Lazy lower triangle of the square matrix `A` (like `LowerTriangular`).
"""
lower(A::AbstractMatrix) = TriangularView(A, :L, false)
"""
    upper(A) -> TriangularView

Lazy upper triangle of the square matrix `A` (like `UpperTriangular`).
"""
upper(A::AbstractMatrix) = TriangularView(A, :U, false)
"""
    unitlower(A) -> TriangularView

Lazy strictly-lower triangle of `A` with a unit diagonal (like `UnitLowerTriangular`).
"""
unitlower(A::AbstractMatrix) = TriangularView(A, :L, true)
"""
    unitupper(A) -> TriangularView

Lazy strictly-upper triangle of `A` with a unit diagonal (like `UnitUpperTriangular`).
"""
unitupper(A::AbstractMatrix) = TriangularView(A, :U, true)

Base.parent(A::TriangularView) = A.parent
Base.size(A::TriangularView) = size(A.parent)
Base.IndexStyle(::Type{<:TriangularView}) = IndexCartesian()
Base.@propagate_inbounds function Base.getindex(
    A::TriangularView{T}, i::Int, j::Int
) where {T}
    @boundscheck checkbounds(A, i, j)
    i == j && return A.unit ? one(T) : @inbounds A.parent[i, i]
    return (A.upper ? i < j : i > j) ? @inbounds(A.parent[i, j]) : zero(T)
end
function Base.transpose(A::TriangularView{T}) where {T<:Number}
    return TriangularView(transpose(A.parent), A.upper ? :L : :U, A.unit)
end
function Base.adjoint(A::TriangularView{T}) where {T<:Number}
    return TriangularView(adjoint(A.parent), A.upper ? :L : :U, A.unit)
end
function Base.similar(A::TriangularView, ::Type{S}, dims::Dims) where {S}
    return similar(A.parent, S, dims)
end
Base.copy(A::TriangularView) = (B=similar(A.parent); copyto!(B, A))
function conjview(A::TriangularView{T}) where {T}
    return T <: Real ? A : TriangularView(conjview(A.parent), A.upper ? :U : :L, A.unit)
end

"""
    SymmetricView(A, uplo::Symbol) <: AbstractMatrix
    HermitianView(A, uplo::Symbol) <: AbstractMatrix

Lazy symmetric / Hermitian matrix read from triangle `uplo` (`:L` or `:U`) of
the square matrix `A`. Prefer [`symmetric`](@ref) and [`hermitian`](@ref).
A Hermitian view reads the diagonal as real.
"""
struct SymmetricView{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    parent::M
    upper::Bool
    function SymmetricView{T,M}(A::M, upper::Bool) where {T,M<:AbstractMatrix{T}}
        Base.require_one_based_indexing(A)
        size(A, 1) == size(A, 2) ||
            throw(DimensionMismatch("symmetric view needs a square matrix, got $(size(A))"))
        return new{T,M}(A, upper)
    end
end
@doc (@doc SymmetricView)
struct HermitianView{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    parent::M
    upper::Bool
    function HermitianView{T,M}(A::M, upper::Bool) where {T,M<:AbstractMatrix{T}}
        Base.require_one_based_indexing(A)
        size(A, 1) == size(A, 2) ||
            throw(DimensionMismatch("Hermitian view needs a square matrix, got $(size(A))"))
        return new{T,M}(A, upper)
    end
end
function SymmetricView(A::AbstractMatrix{T}, uplo::Symbol=:U) where {T}
    return SymmetricView{T,typeof(A)}(A, _uplo_upper(uplo))
end
function HermitianView(A::AbstractMatrix{T}, uplo::Symbol=:U) where {T}
    return HermitianView{T,typeof(A)}(A, _uplo_upper(uplo))
end

"""
    symmetric(A, uplo=:U) -> SymmetricView

Lazy symmetric matrix from triangle `uplo` of `A` (like `Symmetric`).
"""
symmetric(A::AbstractMatrix, uplo::Symbol=:U) = SymmetricView(A, uplo)
"""
    hermitian(A, uplo=:U) -> HermitianView

Lazy Hermitian matrix from triangle `uplo` of `A` (like `Hermitian`).
"""
hermitian(A::AbstractMatrix, uplo::Symbol=:U) = HermitianView(A, uplo)

const _SymLike = Union{SymmetricView,HermitianView}

Base.parent(A::_SymLike) = A.parent
Base.size(A::_SymLike) = size(A.parent)
Base.IndexStyle(::Type{<:_SymLike}) = IndexCartesian()
Base.@propagate_inbounds function Base.getindex(A::SymmetricView, i::Int, j::Int)
    @boundscheck checkbounds(A, i, j)
    return if (A.upper ? i <= j : i >= j)
        @inbounds(A.parent[i, j])
    else
        @inbounds(A.parent[j, i])
    end
end
Base.@propagate_inbounds function Base.getindex(A::HermitianView, i::Int, j::Int)
    @boundscheck checkbounds(A, i, j)
    i == j && return _real_part(@inbounds A.parent[i, i])
    return if (A.upper ? i < j : i > j)
        @inbounds(A.parent[i, j])
    else
        conj(@inbounds A.parent[j, i])
    end
end
@inline _real_part(x::Real) = x
@inline _real_part(x::Complex) = complex(real(x), zero(real(x)))
@inline _real_part(x) = (x + conj(x)) / 2
Base.transpose(A::SymmetricView) = A
Base.adjoint(A::SymmetricView{T}) where {T} = T <: Real ? A : conjview(A)
Base.transpose(A::HermitianView{T}) where {T} = T <: Real ? A : conjview(A)
Base.adjoint(A::HermitianView) = A
Base.similar(A::_SymLike, ::Type{S}, dims::Dims) where {S} = similar(A.parent, S, dims)
Base.copy(A::_SymLike) = (B=similar(A.parent); copyto!(B, A))

# Storage identity for aliasing checks (`Base.mightalias`).
function Base.dataids(A::Union{ConjView,TriangularView,SymmetricView,HermitianView})
    return Base.dataids(parent(A))
end
