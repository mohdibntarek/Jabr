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

Jabr._tri_expr(A::LA.LowerTriangular, ::Symbol) = Jabr._tri_wrap(parent(A), :L, false)
Jabr._tri_expr(A::LA.UpperTriangular, ::Symbol) = Jabr._tri_wrap(parent(A), :U, false)
Jabr._tri_expr(A::LA.UnitLowerTriangular, ::Symbol) = Jabr._tri_wrap(parent(A), :L, true)
Jabr._tri_expr(A::LA.UnitUpperTriangular, ::Symbol) = Jabr._tri_wrap(parent(A), :U, true)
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

# Dense right division for a non-triangular `A`: B / A = (Aᵀ \ Bᵀ)ᵀ, with the
# result in `B`'s family and layout.
function Jabr._dense_rsolve(B::AbstractMatrix, A::AbstractMatrix)
    Jabr._check_zig_args(B, A)
    size(B, 2) == size(A, 1) ||
        throw(DimensionMismatch("B has size $(size(B)), A has size $(size(A))"))
    Xt = Jabr._dense_solve(transpose(A), transpose(B))
    X = Jabr._result(B, A, eltype(Xt), size(B, 1), size(B, 2))
    return copyto!(X, transpose(Xt))
end

# ---------------------------------------------------------------------------
# LinearAlgebra wrappers around Zig matrices, nested ones included
# ---------------------------------------------------------------------------
#
# `*`, `\` and `/` with a LinearAlgebra wrapper around Zig data (such as
# `LowerTriangular(Symmetric(Z))` or `transpose(UpperTriangular(Z))`) run on
# Jabr: the Zig kernels, or an `ArgumentError` for a shape they can't take.
# They never reach LinearAlgebra's generic loops. Each method names one
# concrete outer wrapper kind over a Zig-backed parent, so it is more specific
# than every LinearAlgebra method it shadows; where LinearAlgebra is more
# specific in the other argument, a tie-breaker with that argument's exact
# LinearAlgebra type follows. Wrappers nest up to three deep.

const _WRAPPERS = (
    LA.UpperTriangular,
    LA.LowerTriangular,
    LA.UnitUpperTriangular,
    LA.UnitLowerTriangular,
    LA.Symmetric,
    LA.Hermitian,
    LA.Transpose,
    LA.Adjoint,
)
const _ZigM = Jabr.Zig.LayoutMatrix
const _ZigPacked = Union{
    Jabr.Zig.PackedSymmetric,Jabr.Zig.PackedHermitian,Jabr.Zig.PackedTriangular
}
const _ZigBase = Union{
    _ZigM,
    _ZigPacked,
    Jabr.ConjView{<:Any,<:Union{_ZigM,_ZigPacked}},
    Jabr.TriangularView{<:Any,<:_ZigM},
    Jabr.SymmetricView{<:Any,<:_ZigM},
    Jabr.HermitianView{<:Any,<:_ZigM},
    SubArray{<:Any,2,<:_ZigM},
}
_wrap_over(X) = Union{map(W -> W{<:Any,<:X}, _WRAPPERS)...}
const _ZigWrap1 = _wrap_over(_ZigBase)
const _ZigWrap2 = _wrap_over(_ZigWrap1)
# Parents of the outer wrapper: Zig data under at most two more wrappers.
const _ZigInner = Union{_ZigBase,_ZigWrap1,_ZigWrap2}
_zw(W) = W{<:Any,<:_ZigInner}
# The outer operand types: each wrapper kind over Zig data, and views of Zig
# matrices that are not Zig matrices themselves (e.g. `view(Z, [2, 1], :)`).
const _ZigView = SubArray{<:Any,2,<:_ZigM}
const _OUTER = (map(_zw, _WRAPPERS)..., _ZigView)

# LinearAlgebra's structured types with their own `\`/`/` methods for any
# matrix on the other side.
const _OTHER_SIDE = (
    LA.Diagonal,
    LA.Bidiagonal,
    LA.Tridiagonal,
    LA.SymTridiagonal,
    LA.UpperHessenberg,
    LA.UpperTriangular,
    LA.UnitUpperTriangular,
    LA.LowerTriangular,
    LA.UnitLowerTriangular,
    LA.Symmetric,
    LA.Hermitian,
    LA.Transpose{<:Any,<:LA.Bidiagonal},
    LA.Adjoint{<:Any,<:LA.Bidiagonal},
    LA.Transpose{<:Any,<:LA.Tridiagonal},
    LA.Adjoint{<:Any,<:LA.Tridiagonal},
    # The unions LinearAlgebra's own signatures use.
    Union{LA.LowerTriangular,LA.UpperTriangular},
    Union{LA.UnitLowerTriangular,LA.UnitUpperTriangular},
    Union{LA.Hermitian{T,S},LA.Symmetric{T,S}} where {T,S},
    Union{LA.Adjoint{<:Any,<:LA.Bidiagonal},LA.Transpose{<:Any,<:LA.Bidiagonal}},
)

_zmul(A, B::AbstractVector) = Jabr._mul_vec(A, B)
_zmul(A, B) = Jabr._mul_alloc(A, B)
_zmul(A::AbstractVector, B) = Jabr._mul_alloc(reshape(A, length(A), 1), B)
_zldiv(A, B) = Jabr._tri_solve(A, B)
_zrdiv(B, A) = Jabr._tri_rsolve(B, A)
# A column vector over a 1×1 `A`: a vector, as in LinearAlgebra.
function _zrdiv(x::AbstractVector, A)
    X = _zrdiv(reshape(x, length(x), 1), A)
    return copyto!(Jabr._result_vec(A, x, eltype(X), length(x)), vec(X))
end

for A in _OUTER
    @eval begin
        Base.:*(A::$A, B::AbstractMatrix) = _zmul(A, B)
        Base.:*(A::$A, B::AbstractVector) = _zmul(A, B)
        Base.:*(B::AbstractMatrix, A::$A) = _zmul(B, A)
        Base.:*(B::AbstractVector, A::$A) = _zmul(B, A)
        # Tie-breakers with Jabr's own `*(::AbstractMatrix, ::_JabrMat)`.
        Base.:*(A::$A, B::_JabrMat) = _zmul(A, B)
        Base.:*(B::_JabrMat, A::$A) = _zmul(B, A)
        Base.:\(A::$A, B::AbstractMatrix) = _zldiv(A, B)
        Base.:\(A::$A, B::AbstractVector) = _zldiv(A, B)
        Base.:/(B::AbstractMatrix, A::$A) = _zrdiv(B, A)
        Base.:/(B::AbstractVector, A::$A) = _zrdiv(B, A)
        # Row vectors.
        function Base.:*(x::LA.Adjoint{<:Any,<:AbstractVector}, A::$A)
            return adjoint(Jabr._mul_vec(adjoint(A), parent(x)))
        end
        function Base.:*(x::LA.Transpose{<:Any,<:AbstractVector}, A::$A)
            return transpose(Jabr._mul_vec(transpose(A), parent(x)))
        end
        function Base.:/(u::LA.Adjoint{<:Any,<:AbstractVector}, A::$A)
            return adjoint(Jabr._tri_solve(adjoint(A), parent(u)))
        end
        function Base.:/(u::LA.Transpose{<:Any,<:AbstractVector}, A::$A)
            return transpose(Jabr._tri_solve(transpose(A), parent(u)))
        end
    end
    # Tie-breakers with LinearAlgebra's triangular `\` and `/` methods for
    # structured operands.
    for S in (
        LA.Bidiagonal,
        LA.UpperHessenberg,
        LA.UpperTriangular,
        LA.UnitUpperTriangular,
        LA.LowerTriangular,
        LA.UnitLowerTriangular,
    )
        @eval begin
            Base.:\(A::$A, B::$S) = _zldiv(A, B)
            Base.:/(B::$S, A::$A) = _zrdiv(B, A)
        end
    end
    for B in _OUTER
        @eval begin
            Base.:*(A::$A, B::$B) = _zmul(A, B)
            Base.:\(A::$A, B::$B) = _zldiv(A, B)
            Base.:/(B::$B, A::$A) = _zrdiv(B, A)
        end
    end
end

# Zig data as the right-hand side of `\` or the numerator of `/` (Jabr's own
# `\`/`/` methods take it only as the divisor), with tie-breakers for
# LinearAlgebra's structured operands, Jabr's types and the `_Wrapped`
# methods above.
const _ZigBare = Union{
    _ZigM,
    _ZigPacked,
    Jabr.ConjView{<:Any,<:Union{_ZigM,_ZigPacked}},
    Jabr.TriangularView{<:Any,<:_ZigM},
    Jabr.SymmetricView{<:Any,<:_ZigM},
    Jabr.HermitianView{<:Any,<:_ZigM},
}
const _LATriLayout = Union{map(W -> W{<:Any,<:AbstractLayoutMatrix}, _WRAPPERS[1:4])...}
for A in (_OUTER..., _ZigBare)
    @eval begin
        Base.:\(B::AbstractMatrix, A::$A) = _zldiv(B, A)
        Base.:\(x::AbstractVector, A::$A) = _zldiv(reshape(x, length(x), 1), A)
        Base.:/(A::$A, B::AbstractMatrix) = _zrdiv(A, B)
        Base.:/(A::$A, x::AbstractVector) = _zrdiv(A, reshape(x, length(x), 1))
        Base.:\(B::_JabrMat, A::$A) = _zldiv(B, A)
        Base.:/(A::$A, B::_JabrMat) = _zrdiv(A, B)
    end
    for S in (_OTHER_SIDE..., _LATriLayout)
        @eval begin
            Base.:\(B::$S, A::$A) = _zldiv(B, A)
            Base.:/(A::$A, B::$S) = _zrdiv(A, B)
        end
    end
end
# A wrapper of Zig data on one side and bare Zig data on the other.
for A in _OUTER
    @eval begin
        Base.:\(A::$A, B::_ZigBare) = _zldiv(A, B)
        Base.:/(B::_ZigBare, A::$A) = _zrdiv(B, A)
    end
end

# A column vector times or divided by a Jabr matrix, as an n×1 matrix.
Base.:*(x::AbstractVector, A::_JabrMat) = _zmul(x, A)
Base.:/(x::AbstractVector, A::_JabrMat) = _zrdiv(x, A)

# Tie-breakers with the `_Wrapped` methods above.
for W in _WRAPPERS
    A = W{<:Any,<:_ZigM}
    @eval begin
        Base.:*(A::$A, B::AbstractLayoutMatrix) = _zmul(A, B)
        Base.:*(B::AbstractLayoutMatrix, A::$A) = _zmul(B, A)
        Base.:\(A::$A, B::AbstractLayoutMatrix) = _zldiv(A, B)
        Base.:/(B::AbstractLayoutMatrix, A::$A) = _zrdiv(B, A)
        Base.:\(A::$A, B::_ZigBare) = _zldiv(A, B)
        Base.:/(B::_ZigBare, A::$A) = _zrdiv(B, A)
    end
end

end # module JabrLinearAlgebraExt
