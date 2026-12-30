# LinearAlgebra integration for Jabr (loaded only when LinearAlgebra is).
#
# * Its wrappers are understood by every Jabr entry point, zero-copy:
#   `Transpose`/`Adjoint` flip the layout (an adjoint also conjugates),
#   `LowerTriangular`/`UpperTriangular`/`UnitLowerTriangular`/
#   `UnitUpperTriangular` map to TRMM/TRSM, `Symmetric`/`Hermitian` to
#   SYMM/HEMM.
# * Its BLAS-level functions on Jabr layout matrices and views forward to
#   Jabr's versions: `mul!`, `lmul!`, `rmul!`, `ldiv!`, `rdiv!`, and `*`, `\`,
#   `/` with LinearAlgebra triangular wrappers around layout matrices.
module JabrLinearAlgebraExt

using Jabr
using Jabr: AbstractLayoutMatrix, _JabrMat
using LinearAlgebra
const LA = LinearAlgebra

# ---------------------------------------------------------------------------
# Wrapper normalization
# ---------------------------------------------------------------------------

@inline function Jabr._operand(A::LA.Transpose)
    r = Jabr._operand(parent(A))
    r === nothing && return nothing
    return (Jabr._flipview(r[1]), r[2])
end
@inline function Jabr._operand(A::LA.Adjoint{T}) where {T}
    r = Jabr._operand(parent(A))
    r === nothing && return nothing
    return (Jabr._flipview(r[1]), T <: Real ? r[2] : !r[2])
end

@inline _flip_uplo(u::Symbol) = u === :L ? :U : :L

Jabr._tri_expr(A::LA.LowerTriangular, ::Symbol) = Jabr._tri_expr(parent(A), :L)
Jabr._tri_expr(A::LA.UpperTriangular, ::Symbol) = Jabr._tri_expr(parent(A), :U)
function Jabr._tri_expr(A::LA.UnitLowerTriangular, ::Symbol)
    return Jabr._tri_unit(Jabr._tri_expr(parent(A), :L), true)
end
function Jabr._tri_expr(A::LA.UnitUpperTriangular, ::Symbol)
    return Jabr._tri_unit(Jabr._tri_expr(parent(A), :U), true)
end
function Jabr._tri_expr(A::LA.Transpose, sel::Symbol)
    raw, u, t, un = Jabr._tri_expr(parent(A), _flip_uplo(sel))
    return (raw, u, Jabr._compose_trans('T', t), un)
end
function Jabr._tri_expr(A::LA.Adjoint, sel::Symbol)
    raw, u, t, un = Jabr._tri_expr(parent(A), _flip_uplo(sel))
    return (raw, u, Jabr._compose_trans('C', t), un)
end

Jabr._kind(::LA.AbstractTriangular) = :tri
Jabr._kind(::Union{LA.Symmetric,LA.Hermitian}) = :sym
Jabr._kind(A::Union{LA.Transpose,LA.Adjoint}) = Jabr._kind(parent(A))

Jabr._sym_parts(A::LA.Symmetric) = (parent(A), A.uplo == 'U', false, false)
Jabr._sym_parts(A::LA.Hermitian) = (parent(A), A.uplo == 'U', true, false)
# Sᵀ = S, Hᵀ = conj(H); Sᴴ = conj(S), Hᴴ = H.
function Jabr._sym_parts(A::LA.Transpose)
    P, up, herm, cj = Jabr._sym_parts(parent(A))
    return (P, up, herm, herm ? !cj : cj)
end
function Jabr._sym_parts(A::LA.Adjoint)
    P, up, herm, cj = Jabr._sym_parts(parent(A))
    return (P, up, herm, herm ? cj : !cj)
end

# Packed operands: an explicit `Transpose`/`Adjoint` wrapper becomes the
# (zero-copy) transposed packed matrix.
function Jabr._pk_parts(A::LA.Transpose)
    P, c = Jabr._pk_parts(parent(A))
    return (transpose(P), c)
end
function Jabr._pk_parts(A::LA.Adjoint)
    P, c = Jabr._pk_parts(parent(A))
    return (transpose(P), !c)
end

# Results of products/solves with LinearAlgebra wrappers inherit the
# family and layout of the wrapped Jabr matrix.
function Jabr._family_src(
    A::Union{LA.AbstractTriangular,LA.Symmetric,LA.Hermitian,LA.Transpose,LA.Adjoint}
)
    return Jabr._family_src(parent(A))
end

function __init__()
    Jabr._TRANSPOSE_HOOK[] = transpose
    return nothing
end

# ---------------------------------------------------------------------------
# Forwarding LinearAlgebra's BLAS-level functions
# ---------------------------------------------------------------------------

const _LATri{M} = Union{
    LA.LowerTriangular{<:Any,M},
    LA.UpperTriangular{<:Any,M},
    LA.UnitLowerTriangular{<:Any,M},
    LA.UnitUpperTriangular{<:Any,M},
}
const _LASym{M} = Union{LA.Symmetric{<:Any,M},LA.Hermitian{<:Any,M}}
# LinearAlgebra wrappers around Jabr layout matrices.
const _Wrapped = Union{
    _LATri{<:AbstractLayoutMatrix},
    _LASym{<:AbstractLayoutMatrix},
    LA.Transpose{<:Any,<:AbstractLayoutMatrix},
    LA.Adjoint{<:Any,<:AbstractLayoutMatrix},
}
const _Ours = Union{_JabrMat,_Wrapped}

function LA.mul!(
    C::AbstractLayoutMatrix, A::AbstractVecOrMat, B::AbstractVecOrMat, α::Number, β::Number
)
    return Jabr.mul!(C, A, B, α, β)
end
function LA.mul!(C::StridedMatrix, A::_Ours, B::AbstractVecOrMat, α::Number, β::Number)
    return Jabr.mul!(C, A, B, α, β)
end
function LA.mul!(C::StridedMatrix, A::AbstractVecOrMat, B::_Ours, α::Number, β::Number)
    return Jabr.mul!(C, A, B, α, β)
end
function LA.mul!(C::StridedMatrix, A::_Ours, B::_Ours, α::Number, β::Number)
    return Jabr.mul!(C, A, B, α, β)
end
function LA.mul!(C::StridedVector, A::_Ours, x::StridedVector, α::Number, β::Number)
    return Jabr.mul!(C, A, x, α, β)
end

# A Zig vector result (`A * x` through LinearAlgebra's generic `*`) runs on
# Jabr (the Zig kernels, or an error) rather than LinearAlgebra's loops.
function LA.mul!(
    C::Jabr.Zig.LayoutVector, A::AbstractVecOrMat, B::AbstractVector, α::Number, β::Number
)
    return Jabr.mul!(C, A, B, α, β)
end

# LinearAlgebra's level-1 functions on Zig arrays run the Zig kernels (Zig
# arrays combine only with Zig arrays of their element type).
const _ZigArr = Union{Jabr.Zig.LayoutVector,Jabr.Zig.LayoutMatrix}
function LA.dot(x::_ZigArr, y::_ZigArr)
    size(x) == size(y) ||
        throw(DimensionMismatch("x has size $(size(x)), y has size $(size(y))"))
    return Jabr.BLAS.dotc(x, y)
end
LA.norm(x::_ZigArr) = Jabr.BLAS.nrm2(x)
function LA.axpy!(a::Number, x::_ZigArr, y::_ZigArr)
    size(x) == size(y) ||
        throw(DimensionMismatch("x has size $(size(x)), y has size $(size(y))"))
    return Jabr.BLAS.axpy!(a, x, y)
end
function LA.axpby!(a::Number, x::_ZigArr, b::Number, y::_ZigArr)
    size(x) == size(y) ||
        throw(DimensionMismatch("x has size $(size(x)), y has size $(size(y))"))
    return Jabr.BLAS.axpby!(a, x, b, y)
end

LA.lmul!(A::_Ours, B::AbstractVecOrMat) = Jabr.lmul!(A, B)
LA.rmul!(A::AbstractMatrix, B::_JabrMat) = Jabr.rmul!(A, B)
LA.rmul!(A::Union{StridedMatrix,AbstractLayoutMatrix}, B::_Wrapped) = Jabr.rmul!(A, B)
function LA.ldiv!(
    A::Union{Jabr.TriangularView,_LATri{<:AbstractLayoutMatrix}}, B::AbstractVecOrMat
)
    return Jabr.ldiv!(A, B)
end
function LA.rdiv!(
    A::AbstractMatrix, B::Union{Jabr.TriangularView,_LATri{<:AbstractLayoutMatrix}}
)
    return Jabr.rdiv!(A, B)
end

Base.:*(A::_Wrapped, B::AbstractLayoutMatrix) = Jabr._mul_alloc(A, B)
Base.:*(A::AbstractLayoutMatrix, B::_Wrapped) = Jabr._mul_alloc(A, B)
Base.:\(A::_LATri{<:AbstractLayoutMatrix}, B::AbstractLayoutMatrix) = Jabr._tri_solve(A, B)
Base.:/(B::AbstractLayoutMatrix, A::_LATri{<:AbstractLayoutMatrix}) = Jabr._tri_rsolve(B, A)

# Row vectors times / divided by Jabr matrices (tie-breakers with
# LinearAlgebra's `AdjOrTransAbsVec` methods).
function Base.:*(x::LA.Adjoint{<:Any,<:AbstractVector}, A::_JabrMat)
    return adjoint(adjoint(A) * parent(x))
end
function Base.:*(x::LA.Transpose{<:Any,<:AbstractVector}, A::_JabrMat)
    return transpose(transpose(A) * parent(x))
end
function Base.:/(u::LA.Adjoint{<:Any,<:AbstractVector}, A::_JabrMat)
    return adjoint(adjoint(A) \ parent(u))
end
function Base.:/(u::LA.Transpose{<:Any,<:AbstractVector}, A::_JabrMat)
    return transpose(transpose(A) \ parent(u))
end

# ---------------------------------------------------------------------------
# Sparse matrix integration
# ---------------------------------------------------------------------------

const _SparseMat = Jabr.SparseMatrixCSC
const _SparseSym = Union{LA.Symmetric{<:Any,<:_SparseMat},LA.Hermitian{<:Any,<:_SparseMat}}
_sparse_sym(A::LA.Symmetric{<:Any,<:_SparseMat}) = Jabr.symmetric(A.data, Symbol(A.uplo))
_sparse_sym(A::LA.Hermitian{<:Any,<:_SparseMat}) = Jabr.hermitian(A.data, Symbol(A.uplo))

LA.cholesky(A::_SparseMat; kwargs...) = Jabr.cholesky(A; kwargs...)
LA.cholesky(A::_SparseSym; kwargs...) = Jabr.cholesky(_sparse_sym(A); kwargs...)
LA.ldlt(A::_SparseMat; kwargs...) = Jabr.ldlt(A; kwargs...)
LA.ldlt(A::_SparseSym; kwargs...) = Jabr.ldlt(_sparse_sym(A); kwargs...)
LA.lu(A::_SparseMat; kwargs...) = Jabr.lu(A; kwargs...)
LA.qr(A::_SparseMat; kwargs...) = Jabr.qr(A; kwargs...)
LA.lq(A::_SparseMat; kwargs...) = Jabr.lq(A; kwargs...)
LA.factorize(A::_SparseMat; kwargs...) = Jabr.factorize(A; kwargs...)
LA.factorize(A::_SparseSym; kwargs...) = Jabr.factorize(_sparse_sym(A); kwargs...)

LA.rank(F::Jabr.QrFactor) = Jabr.rank(F)
LA.rank(F::Jabr.LuFactor) = Jabr.rank(F)
LA.rank(F::Jabr.KluFactor) = Jabr.rank(F)
LA.rank(F::Jabr.LdltSimplicialFactor) = Jabr.rank(F)
LA.rank(F::Jabr.LdltFactor) = Jabr.rank(F)
LA.rank(F::Jabr.LdltBunchKaufmanFactor) = Jabr.rank(F)
LA.rank(F::Jabr.SimplicialFactor) = Jabr.rank(F)
LA.rank(F::Jabr.AbstractSupernodal) = Jabr.rank(F)
LA.rank(F::Jabr.LqFactor) = Jabr.rank(F)
LA.rank(F::Jabr.WideQrFactor) = Jabr.rank(F)

const _SparseFactorAll = Union{
    Jabr.LuFactor,
    Jabr.KluFactor,
    Jabr.LdltSimplicialFactor,
    Jabr.LdltFactor,
    Jabr.LdltBunchKaufmanFactor,
    Jabr.SimplicialFactor,
    Jabr.AbstractSupernodal,
    Jabr.QrFactor,
    Jabr.LqFactor,
    Jabr.WideQrFactor,
}
LA.det(F::_SparseFactorAll) = Jabr.det(F)
LA.logabsdet(F::_SparseFactorAll) = Jabr.logabsdet(F)
LA.logdet(F::_SparseFactorAll) = Jabr.logdet(F)

LA.norm(A::_SparseMat, p::Real=2) = Jabr.norm(A, p)
LA.istril(A::_SparseMat, k::Integer=0) = Jabr.istril(A, k)
LA.istriu(A::_SparseMat, k::Integer=0) = Jabr.istriu(A, k)
LA.issymmetric(A::_SparseMat) = Jabr.issymmetric(A)
LA.ishermitian(A::_SparseMat) = Jabr.ishermitian(A)

function LA.mul!(y::AbstractVector, A::_SparseMat, x::AbstractVector, α::Number, β::Number)
    return Jabr.mul!(y, A, x, α, β)
end
LA.mul!(y::AbstractVector, A::_SparseMat, x::AbstractVector) = Jabr.mul!(y, A, x)

LA.lmul!(Q::Jabr.SparseQRQ, B::AbstractVecOrMat) = Jabr.lmul!(Q, B)
LA.lmul!(A::Jabr.SparseAdjointQRQ, B::AbstractVecOrMat) = Jabr.lmul!(A, B)
LA.rmul!(B::AbstractVecOrMat, Q::Jabr.SparseQRQ) = Jabr.rmul!(B, Q)
LA.rmul!(B::AbstractVecOrMat, A::Jabr.SparseAdjointQRQ) = Jabr.rmul!(B, A)

const _SparseSymView = Union{
    Jabr.SymmetricView{<:Any,<:_SparseMat},Jabr.HermitianView{<:Any,<:_SparseMat}
}
LA.cholesky(A::_SparseSymView; kwargs...) = Jabr.cholesky(A; kwargs...)
LA.ldlt(A::_SparseSymView; kwargs...) = Jabr.ldlt(A; kwargs...)
LA.factorize(A::_SparseSymView; kwargs...) = Jabr.factorize(A; kwargs...)

end # module JabrLinearAlgebraExt
