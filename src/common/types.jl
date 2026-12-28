# Common factor types shared by the sparse simplicial backends.

abstract type AbstractNativeLinearAlgebra{T} end
abstract type AbstractFactorStyle end
struct CholStyle <: AbstractFactorStyle end
struct LdltStyle <: AbstractFactorStyle end

# Simplicial Cholesky factor: L is lower-triangular sparse CSC and
# `A[p, p] ≈ L * L'`.
struct SimplicialFactor{T} <: AbstractNativeLinearAlgebra{T}
    L::SparseMatrixCSC{T}
    p::Vector{Int}
    ip::Vector{Int}
    colcount::Vector{Int}
end

# Simplicial LDLᵀ factor: L is unit lower-triangular sparse CSC and D is the
# diagonal 1×1 block vector, with `A[p, p] ≈ L * D * L'`.
abstract type AbstractLdlt{T} <: AbstractNativeLinearAlgebra{T} end
struct LdltSimplicialFactor{T} <: AbstractLdlt{T}
    L::SparseMatrixCSC{T}
    D::Vector{T}
    p::Vector{Int}
    ip::Vector{Int}
end

perm(F::SimplicialFactor) = F.p
perm(F::LdltSimplicialFactor) = F.p

"""
    colperm(F) -> Vector{Int}

Column permutation of a factor or analysis plan (1-based `p[new] = old`). For
the symmetric factorizations in this slice this equals `perm(F)`.
"""
colperm(F::AbstractNativeLinearAlgebra) = perm(F)

Base.eltype(::AbstractNativeLinearAlgebra{T}) where {T} = T
Base.eltype(::Type{<:AbstractNativeLinearAlgebra{T}}) where {T} = T
