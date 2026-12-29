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
Jabr._tri_expr(A::LA.UnitLowerTriangular, ::Symbol) = Jabr._tri_unit(Jabr._tri_expr(parent(A), :L), true)
Jabr._tri_expr(A::LA.UnitUpperTriangular, ::Symbol) = Jabr._tri_unit(Jabr._tri_expr(parent(A), :U), true)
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
Jabr._family_src(A::Union{LA.AbstractTriangular,LA.Symmetric,LA.Hermitian,LA.Transpose,LA.Adjoint}) =
    Jabr._family_src(parent(A))

function __init__()
    Jabr._TRANSPOSE_HOOK[] = transpose
    return nothing
end

# ---------------------------------------------------------------------------
# Forwarding LinearAlgebra's BLAS-level functions
# ---------------------------------------------------------------------------

const _LATri{M} = Union{LA.LowerTriangular{<:Any,M},LA.UpperTriangular{<:Any,M},
                        LA.UnitLowerTriangular{<:Any,M},LA.UnitUpperTriangular{<:Any,M}}
const _LASym{M} = Union{LA.Symmetric{<:Any,M},LA.Hermitian{<:Any,M}}
# LinearAlgebra wrappers around Jabr layout matrices.
const _Wrapped = Union{_LATri{<:AbstractLayoutMatrix},_LASym{<:AbstractLayoutMatrix},
                       LA.Transpose{<:Any,<:AbstractLayoutMatrix},LA.Adjoint{<:Any,<:AbstractLayoutMatrix}}
const _Ours = Union{_JabrMat,_Wrapped}

LA.mul!(C::AbstractLayoutMatrix, A::AbstractVecOrMat, B::AbstractVecOrMat, α::Number, β::Number) =
    Jabr.mul!(C, A, B, α, β)
LA.mul!(C::StridedMatrix, A::_Ours, B::AbstractVecOrMat, α::Number, β::Number) =
    Jabr.mul!(C, A, B, α, β)
LA.mul!(C::StridedMatrix, A::AbstractVecOrMat, B::_Ours, α::Number, β::Number) =
    Jabr.mul!(C, A, B, α, β)
LA.mul!(C::StridedMatrix, A::_Ours, B::_Ours, α::Number, β::Number) = Jabr.mul!(C, A, B, α, β)
LA.mul!(C::StridedVector, A::_Ours, x::StridedVector, α::Number, β::Number) =
    Jabr.mul!(C, A, x, α, β)

LA.lmul!(A::_Ours, B::AbstractVecOrMat) = Jabr.lmul!(A, B)
LA.rmul!(A::AbstractMatrix, B::_JabrMat) = Jabr.rmul!(A, B)
LA.rmul!(A::Union{StridedMatrix,AbstractLayoutMatrix}, B::_Wrapped) = Jabr.rmul!(A, B)
LA.ldiv!(A::Union{Jabr.TriangularView,_LATri{<:AbstractLayoutMatrix}}, B::AbstractVecOrMat) =
    Jabr.ldiv!(A, B)
LA.rdiv!(A::AbstractMatrix, B::Union{Jabr.TriangularView,_LATri{<:AbstractLayoutMatrix}}) =
    Jabr.rdiv!(A, B)

Base.:*(A::_Wrapped, B::AbstractLayoutMatrix) = Jabr._mul_alloc(A, B)
Base.:*(A::AbstractLayoutMatrix, B::_Wrapped) = Jabr._mul_alloc(A, B)
Base.:\(A::_LATri{<:AbstractLayoutMatrix}, B::AbstractLayoutMatrix) = Jabr._tri_solve(A, B)
Base.:/(B::AbstractLayoutMatrix, A::_LATri{<:AbstractLayoutMatrix}) = Jabr._tri_rsolve(B, A)

# Row vectors times / divided by Jabr matrices (tie-breakers with
# LinearAlgebra's `AdjOrTransAbsVec` methods).
Base.:*(x::LA.Adjoint{<:Any,<:AbstractVector}, A::_JabrMat) = adjoint(adjoint(A) * parent(x))
Base.:*(x::LA.Transpose{<:Any,<:AbstractVector}, A::_JabrMat) = transpose(transpose(A) * parent(x))
Base.:/(u::LA.Adjoint{<:Any,<:AbstractVector}, A::_JabrMat) = adjoint(adjoint(A) \ parent(u))
Base.:/(u::LA.Transpose{<:Any,<:AbstractVector}, A::_JabrMat) = transpose(transpose(A) \ parent(u))

end # module JabrLinearAlgebraExt
