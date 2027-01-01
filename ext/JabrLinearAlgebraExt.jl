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

# A view of a Zig matrix as the destination (e.g. with a permuted index, which
# is not a `StridedMatrix`) runs on Jabr too: the Zig kernels or an error.
function LA.mul!(
    C::Jabr._ZigSub, A::AbstractVecOrMat, B::AbstractVecOrMat, α::Number, β::Number
)
    return Jabr.mul!(C, A, B, α, β)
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
# LinearAlgebra's `Symmetric`/`Hermitian` of a Jabr matrix: Jabr's dense solve
# (LinearAlgebra's would factor a copy with its generic `lu!`, which throws on
# Jabr matrices).
Base.:\(A::_LASym{<:AbstractLayoutMatrix}, B::AbstractLayoutMatrix) = Jabr._tri_solve(A, B)
Base.:/(B::AbstractLayoutMatrix, A::_LASym{<:AbstractLayoutMatrix}) = Jabr._tri_rsolve(B, A)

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
# result in `B`'s family and layout (`A`'s when `B` is a plain matrix).
function Jabr._dense_rsolve(B::AbstractMatrix, A::AbstractMatrix)
    Jabr._check_zig_args(B, A)
    LA.checksquare(A)  # no least-squares `/`
    size(B, 2) == size(A, 1) ||
        throw(DimensionMismatch("B has size $(size(B)), A has size $(size(A))"))
    Xt = Jabr._dense_solve(transpose(A), transpose(B))
    X = Jabr._result(B, A, eltype(Xt), size(B, 1), size(B, 2))
    return copyto!(X, transpose(Xt))
end

# ---------------------------------------------------------------------------
# LinearAlgebra wrappers of Zig data are Jabr views
# ---------------------------------------------------------------------------
#
# Zig data never sits inside a LinearAlgebra wrapper, where LinearAlgebra's
# generic code would run on it: `UpperTriangular(Z)` is `upper(Z)`,
# `Symmetric(Z, :L)` is `symmetric(Z, :L)`, `Transpose(Z)` is `transpose(Z)`
# (the flipped Zig matrix), and so on, at any nesting depth
# (`LowerTriangular(Symmetric(Z))` is `lower(symmetric(Z))`). Jabr's own
# `*`, `\`, `/`, `mul!`, ... then take them: the Zig kernels, or an
# `ArgumentError`. Wrappers of other data are LinearAlgebra's as usual.

const _ZigM = Jabr.Zig.LayoutMatrix
const _ZigSub = Jabr._ZigSub
const _ZigOrView = Jabr._ZigOrView
const _zigtype = Jabr._zigtype

# The transpose of a view of a Zig matrix is a view of its (flipped) transpose.
_transpose(A) = transpose(A)
# Row and column index vectors (a view of the flipped transpose), or one
# matrix-shaped index (`view(Z, 1, M)`, `view(Z, M)`; permuted).
_rowcol(I) = length(I) == 2 && all(i -> i isa AbstractVector, I)
_big(I) = filter(i -> !(i isa Union{Integer,CartesianIndex}), I)
_onematrix(I) = (b=_big(I); length(b) == 1 && b[1] isa AbstractMatrix)
function _transpose(A::_ZigSub)
    I = parentindices(A)
    _rowcol(I) && return view(transpose(parent(A)), reverse(I)...)
    if _onematrix(I)
        return view(parent(A), map(i -> i isa AbstractMatrix ? permutedims(i) : i, I)...)
    end
    return throw(
        ArgumentError(
            "Jabr.Zig: no transpose of this view of a Zig matrix ($(typeof(A))); copy it first",
        ),
    )
end
_adjoint(A) = adjoint(A)
_adjoint(A::_ZigSub) = Jabr.conjview(_transpose(A))

# As in LinearAlgebra, wrapping a matrix that already has the structure
# returns it (`UpperTriangular(upper(Z)) === upper(Z)`,
# `Symmetric(symmetric(Z, :L))`, a matching packed matrix), and
# `Symmetric`/`Hermitian` of the other kind rewrap its parent.
for (W, f, up, unit) in (
    (LA.UpperTriangular, Jabr.upper, true, false),
    (LA.LowerTriangular, Jabr.lower, false, false),
    (LA.UnitUpperTriangular, Jabr.unitupper, true, true),
    (LA.UnitLowerTriangular, Jabr.unitlower, false, true),
)
    @eval function (::Type{$W})(A::_ZigOrView)
        _zigtype(typeof(A)) || return invoke($W, Tuple{AbstractMatrix}, A)
        A isa Union{Jabr.TriangularView,Jabr.Zig.PackedTriangular} &&
            A.upper == $up &&
            A.unit == $unit &&
            return A
        return $f(A)
    end
end
# The stored diagonal entry (a Hermitian view reads it as real).
_stored_diag(A::Jabr.HermitianView, i) = parent(A)[i, i]
_stored_diag(A::Jabr.Zig.PackedHermitian, i) = Jabr._pk_load(A, i, i)
_stored_diag(A, i) = A[i, i]
for (W, V, PV, f, OV, POV) in (
    (
        LA.Symmetric,
        Jabr.SymmetricView,
        Jabr.Zig.PackedSymmetric,
        Jabr.symmetric,
        Jabr.HermitianView,
        Jabr.Zig.PackedHermitian,
    ),
    (
        LA.Hermitian,
        Jabr.HermitianView,
        Jabr.Zig.PackedHermitian,
        Jabr.hermitian,
        Jabr.SymmetricView,
        Jabr.Zig.PackedSymmetric,
    ),
)
    @eval begin
        function (::Type{$W})(A::_ZigOrView)
            _zigtype(typeof(A)) || return invoke($W, Tuple{AbstractMatrix}, A)
            u = A isa Union{$V,$PV,$OV,$POV} && !A.upper ? :L : :U
            return $W(A, u)
        end
        function (::Type{$W})(A::_ZigOrView, uplo::Symbol)
            _zigtype(typeof(A)) || return invoke($W, Tuple{AbstractMatrix,Symbol}, A, uplo)
            A isa Union{$V,$PV,$OV,$POV} || return $f(A, uplo)
            A.upper == Jabr._uplo_upper(uplo) || throw(
                ArgumentError(string("Cannot construct ", $W, "; uplo doesn't match"))
            )
            A isa Union{$V,$PV} && return A
            # The other kind, as LinearAlgebra's `Symmetric(::Hermitian)`.
            $W === LA.Symmetric &&
                !(eltype(A) <: Real) &&
                any(i -> !isreal(_stored_diag(A, i)), axes(A, 1)) &&
                throw(
                    ArgumentError(
                        "Cannot construct Symmetric(Hermitian)); diagonal contains complex values",
                    ),
                )
            A isa $OV && return $f(parent(A), uplo)
            # A packed matrix of the other kind: the same storage.
            T, L = typeof(A).parameters
            return $PV{T,L}(A.mem, A.offset, A.n, A.upper)
        end
    end
end
function LA.Transpose(A::_ZigOrView)
    _zigtype(typeof(A)) && return _transpose(A)
    return invoke(LA.Transpose, Tuple{Any}, A)
end
function LA.Adjoint(A::_ZigOrView)
    _zigtype(typeof(A)) && return _adjoint(A)
    return invoke(LA.Adjoint, Tuple{Any}, A)
end

# ---------------------------------------------------------------------------
# Zig data on the other side of `\` and `/`
# ---------------------------------------------------------------------------
#
# Jabr's own `\` and `/` take Zig data as the divisor. As the right-hand side
# of `\` or the numerator of `/` (`P \ Z`, `Z / P`), it also runs on Jabr:
# the Zig kernels, or an `ArgumentError` when the other operand isn't on Zig.
# Tie-breakers use LinearAlgebra's own types for the other operand.

const _ZigData = Jabr._ZigData
const _ldiv_other = Jabr._ldiv_other
const _rdiv_other = Jabr._rdiv_other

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
    # Jabr's own and the `_Wrapped` methods above.
    _JabrMat,
    _LATri{<:AbstractLayoutMatrix},
    _LASym{<:AbstractLayoutMatrix},
)
const _RowVec = Union{
    LA.Adjoint{<:Any,<:AbstractVector},LA.Transpose{<:Any,<:AbstractVector}
}

Base.:\(B::AbstractMatrix, A::_ZigData) = _ldiv_other(B, A)
Base.:/(A::_ZigData, B::AbstractMatrix) = _rdiv_other(A, B)
for S in _OTHER_SIDE
    @eval begin
        Base.:\(B::$S, A::_ZigData) = _ldiv_other(B, A)
        Base.:/(A::_ZigData, B::$S) = _rdiv_other(A, B)
    end
end
# A Zig vector on the right of `\` (also `x' / B`, which LinearAlgebra
# computes as `B' \ x`).
Base.:\(B::AbstractMatrix, x::Jabr._ZigVec) = Jabr._tri_solve(B, x)
for S in _OTHER_SIDE
    @eval Base.:\(B::$S, x::Jabr._ZigVec) = Jabr._tri_solve(B, x)
end
# A Zig vector divided by another divisor (`zv / P`): Jabr's mixing error.
function _zigvec_rdiv(x, B)
    Jabr._check_zig_args(x, B)
    return invoke(/, Tuple{AbstractVector,AbstractMatrix}, x, B)
end
Base.:/(x::Jabr._ZigVec, B::AbstractMatrix) = _zigvec_rdiv(x, B)
for S in _OTHER_SIDE
    S === _JabrMat && continue
    @eval Base.:/(x::Jabr._ZigVec, B::$S) = _zigvec_rdiv(x, B)
end
# Dividing by a row vector is LinearAlgebra's least-squares solve, which
# works through Jabr's products.
Base.:/(A::_ZigData, x::_RowVec) = invoke(/, Tuple{AbstractMatrix,typeof(x)}, A, x)
# `x' \ A` and `A / x` with a vector `x` are LinearAlgebra's least-squares
# solves by its generic QR, which Zig data doesn't run.
function Base.:\(x::_RowVec, A::_ZigData)
    _zigtype(typeof(A)) && _la_numeric_error(:\, A)
    return invoke(\, Tuple{typeof(x),AbstractMatrix}, x, A)
end
function Base.:/(A::_ZigData, x::AbstractVector)
    _zigtype(typeof(A)) && _la_numeric_error(:/, A)
    return invoke(/, Tuple{AbstractMatrix,typeof(x)}, A, x)
end

# Plain and Zig vectors (other packages' vectors keep their methods).
const _ColVec = Union{Vector,Jabr._ZigVec}
# A column vector times or divided by a Jabr matrix (as an n×1 matrix; the
# quotient is a vector, as in LinearAlgebra).
function Base.:*(x::_ColVec, A::_JabrMat)
    X = reshape(x, length(x), 1)
    Jabr._check_mul_dims(X, A)
    Jabr._check_zig_args(X, A)
    T = promote_type(eltype(x), eltype(A))
    C = Jabr._result(A, X, T, length(x), size(A, 2))  # `A`'s family and layout
    return mul!(C, Jabr._with_eltype(T, X), Jabr._with_eltype(T, A), true, false)
end
function Base.:/(x::_ColVec, A::_JabrMat)
    X = Jabr._tri_rsolve(reshape(x, length(x), 1), A)
    return copyto!(Jabr._result_vec(A, x, eltype(X), length(x)), vec(X))
end
# Tie-breaker with the Zig-vector `/` above.
Base.:/(x::Jabr._ZigVec, A::_JabrMat) = invoke(/, Tuple{_ColVec,_JabrMat}, x, A)

# ---------------------------------------------------------------------------
# LinearAlgebra's factorizations and matrix functions
# ---------------------------------------------------------------------------
#
# These run LinearAlgebra's generic Julia code. On Jabr matrices (Zig or
# Julia family, packed, Jabr views of any data, and LinearAlgebra's structure
# wrappers of these) they throw: Jabr matrices use
# Jabr's methods (`Jabr.cholesky`, `Jabr.lu`, ...), and Zig data never runs
# Julia's generic code (which also relies on `Hermitian(A) isa Hermitian`).

const _JABR_FACTOR = (
    :cholesky, :cholesky!, :bunchkaufman, :ldlt, :ldlt!, :lu, :lu!, :qr, :qr!, :lq, :lq!
)
# Jabr's eigen/SVD take one matrix (no generalized problems, no in-place forms).
const _JABR_SPECTRAL = (:eigen, :eigvals, :svd, :svdvals)

# Jabr matrices: layout and packed matrices of either family, views of Zig
# matrices, and Jabr views of any data.
const _JabrAny = Union{
    Jabr.AbstractLayoutMatrix,Jabr.AbstractPackedMatrix,Jabr._ZigSub,Jabr._JabrView
}
const _ZigVecs = Union{
    Jabr._ZigVec,LA.Adjoint{<:Any,<:Jabr._ZigVec},LA.Transpose{<:Any,<:Jabr._ZigVec}
}
# LinearAlgebra's structure wrappers of Jabr matrices, up to two deep
# (`Symmetric(J)`, `LowerTriangular(Symmetric(J))` of a Julia-family `J`; Zig
# data is never wrapped, see above). `Transpose`/`Adjoint` of a layout matrix
# is a layout matrix.
const _LAStruct{M} = Union{
    LA.LowerTriangular{<:Any,M},
    LA.UpperTriangular{<:Any,M},
    LA.UnitLowerTriangular{<:Any,M},
    LA.UnitUpperTriangular{<:Any,M},
    LA.Symmetric{<:Any,M},
    LA.Hermitian{<:Any,M},
}
const _LAWrap1 = _LAStruct{<:_JabrAny}
const _LAWrapJabr = Union{_LAWrap1,_LAStruct{<:_LAWrap1}}
# Throws for the first Jabr argument (every method using this has one).
function _la_numeric(F, f, args...; kwargs...)
    for A in args
        A isa Union{_JabrAny,_ZigVecs,_LAWrapJabr} && _la_numeric_error(f, A, length(args))
    end
    return throw(ArgumentError("Jabr: no Jabr matrix among the arguments of `$f`"))
end

function _la_numeric_error(f, A, nargs=1)
    alt = if f in _JABR_FACTOR || (f in _JABR_SPECTRAL && nargs == 1)
        "use `Jabr.$f` or "
    elseif f === :factorize
        "use `Jabr.cholesky`, `Jabr.lu`, ... or "
    else
        ""
    end
    return throw(
        ArgumentError(
            "Jabr: LinearAlgebra's `$f` would run Julia's generic code on a Jabr matrix ($(typeof(A))); " *
            alt *
            "convert with `Matrix(A)`",
        ),
    )
end

# LinearAlgebra specializes many of these functions on its wrappers
# (`cholesky(::RealHermSymComplexHerm)`, `det(::UpperTriangular)`, ...), which
# would run its generic code on a wrapped Jabr matrix (or give a `MethodError`
# instead of the guard's error): a method for the wrapped-Jabr types plus, per
# such LinearAlgebra method, a tie-breaker on the intersection of its
# signature with them (more specific than both, so no ambiguities).
function _wrap_numeric_methods(M, f, F)
    # Keys compare with `==` (type equality): an equal signature written
    # differently would overwrite a method.
    seen = Any[]
    function emit!(key, ex)
        any(==(key), seen) && return nothing
        push!(seen, key)
        Core.eval(@__MODULE__, ex)
        return nothing
    end
    emit!(
        (_LAWrapJabr,),
        :(
            $M.$f(A::_LAWrapJabr; kwargs...) =
                _la_numeric($F, $(QuoteNode(f)), A; kwargs...)
        ),
    )
    for m in methods(F)
        m.module === (@__MODULE__) && continue
        sig = Base.unwrap_unionall(m.sig)
        np = length(sig.parameters)
        2 <= np <= 4 || continue
        any(Base.isvarargtype, sig.parameters) && continue
        I = typeintersect(Base.rewrap_unionall(sig.parameters[2], m.sig), _LAWrapJabr)
        I === Union{} && continue
        Xs = Any[Base.rewrap_unionall(sig.parameters[i], m.sig) for i in 3:np]
        xs = [Symbol(:x, i) for i in eachindex(Xs)]
        args = [:($x::$X) for (x, X) in zip(xs, Xs)]
        emit!(
            (I, Xs...),
            :(
                $M.$f(A::$I, $(args...); kwargs...) =
                    _la_numeric($F, $(QuoteNode(f)), A, $(xs...); kwargs...)
            ),
        )
    end
    return nothing
end

for (M, fs) in (
    (
        LA,
        (
            :cholesky,
            :cholesky!,
            :bunchkaufman,
            :bunchkaufman!,
            :lu,
            :lu!,
            :qr,
            :qr!,
            :lq,
            :lq!,
            :ldlt,
            :ldlt!,
            :factorize,
            :eigen,
            :eigen!,
            :eigvals,
            :eigvals!,
            :eigvecs,
            :eigmax,
            :eigmin,
            :svd,
            :svd!,
            :svdvals,
            :svdvals!,
            :schur,
            :schur!,
            :hessenberg,
            :hessenberg!,
            :det,
            :logdet,
            :logabsdet,
            :isposdef,
            :isposdef!,
            :pinv,
            :nullspace,
            :cond,
            :opnorm,
            :rank,
        ),
    ),
    (
        Base,
        (
            :inv,
            :exp,
            :log,
            :sqrt,
            :cbrt,
            :cis,
            :cos,
            :sin,
            :sincos,
            :tan,
            :sec,
            :csc,
            :cot,
            :cosh,
            :sinh,
            :tanh,
            :sech,
            :csch,
            :coth,
            :acos,
            :asin,
            :atan,
            :asec,
            :acsc,
            :acot,
            :acosh,
            :asinh,
            :atanh,
            :asech,
            :acsch,
            :acoth,
        ),
    ),
)
    for f in fs
        F = getfield(M, f)
        @eval $M.$f(A::_JabrAny; kwargs...) = _la_numeric($F, $(QuoteNode(f)), A; kwargs...)
        _wrap_numeric_methods(M, f, F)
        # LinearAlgebra's two-argument forms on any matrix (pivoting, ...),
        # each signature once.
        seen = Set{Any}()
        for m in methods(F)
            sig = Base.unwrap_unionall(m.sig)
            length(sig.parameters) == 3 || continue
            AbstractMatrix <: Base.rewrap_unionall(sig.parameters[2], m.sig) || continue
            X = Base.rewrap_unionall(sig.parameters[3], m.sig)
            key = Base.isvarargtype(sig.parameters[3]) ? :vararg : X
            key in seen && continue
            push!(seen, key)
            if Base.isvarargtype(sig.parameters[3])  # `lu(A, args...)`
                @eval function $M.$f(A::_JabrAny, x, xs...; kwargs...)
                    return _la_numeric($F, $(QuoteNode(f)), A, x, xs...; kwargs...)
                end
                continue
            end
            @eval function $M.$f(A::_JabrAny, x::$X; kwargs...)
                return _la_numeric($F, $(QuoteNode(f)), A, x; kwargs...)
            end
            # Two-matrix forms (`eigen(A, B)`): a Jabr matrix second too.
            X <: AbstractMatrix && AbstractMatrix <: X || continue
            @eval begin
                function $M.$f(A::AbstractMatrix, B::_JabrAny; kwargs...)
                    return _la_numeric($F, $(QuoteNode(f)), A, B; kwargs...)
                end
                function $M.$f(A::_JabrAny, B::_JabrAny; kwargs...)
                    return _la_numeric($F, $(QuoteNode(f)), A, B; kwargs...)
                end
            end
        end
    end
end
# Tie-breakers with LinearAlgebra's `svd(A::AbstractMatrix{T}, B::AbstractMatrix{T})`.
const _JabrAnyT{T} = Union{
    Jabr.AbstractLayoutMatrix{T},
    Jabr.AbstractPackedMatrix{T},
    SubArray{T,2,<:Jabr.Zig.LayoutMatrix},
    Jabr.ConjView{T},
    Jabr.TriangularView{T},
    Jabr.SymmetricView{T},
    Jabr.HermitianView{T},
}
for (TA, TB) in (
    (:(AbstractMatrix{T}), :(_JabrAnyT{T})),
    (:(_JabrAnyT{T}), :(AbstractMatrix{T})),
    (:(_JabrAnyT{T}), :(_JabrAnyT{T})),
)
    @eval function LA.svd(A::$TA, B::$TB; kwargs...) where {T<:LA.BlasFloat}
        return _la_numeric(LA.svd, :svd, A, B; kwargs...)
    end
end
# Non-negative integer powers are products (Jabr's `*`; negative ones need
# `inv`, which throws); others are matrix functions.
Base.:^(A::_JabrAny, p::Integer) = invoke(^, Tuple{AbstractMatrix,Integer}, A, p)
Base.:^(A::_JabrAny, p::Number) = _la_numeric(^, :^, A, p)
function Base.:^(A::_JabrAny, p::Real)
    # An integer-valued power is a product, as in LinearAlgebra.
    isinteger(p) && return A^Integer(p)
    return _la_numeric(^, :^, A, p)
end
# `b^A` is a matrix function too (`ℯ^A` is `exp(A)`).
Base.:^(b::Number, A::_JabrAny) = _la_numeric(^, :^, b, A)
Base.:^(::Irrational{:ℯ}, A::_JabrAny) = exp(A)

# LinearAlgebra's factorizations (`lu(P) \ Z`, `Z / qr(P)`) on Zig data.
const _LAFact = Union{
    LA.Factorization,
    LA.Adjoint{<:Any,<:LA.Factorization},
    LA.Transpose{<:Any,<:LA.Factorization},
}
for (op, pos) in ((:\, 2), (:/, 1))
    F = getfield(Base, op)
    sigs = Any[_LAFact]
    for m in methods(F)
        sig = Base.unwrap_unionall(m.sig)
        length(sig.parameters) == 3 || continue
        T = Base.rewrap_unionall(sig.parameters[pos == 2 ? 2 : 3], m.sig)
        O = Base.rewrap_unionall(sig.parameters[pos + 1], m.sig)
        T <: _LAFact && _ZigOrView <: O && push!(sigs, T)
    end
    Zs = pos == 2 ? (_ZigData, Jabr._ZigVec) : (_ZigData, _ZigVecs)
    for T in unique(sigs), Z in Zs
        if pos == 2
            @eval (::typeof($F))(D::$T, B::$Z) = _la_numeric($F, $(QuoteNode(op)), D, B)
        else
            @eval (::typeof($F))(B::$Z, D::$T) = _la_numeric($F, $(QuoteNode(op)), B, D)
        end
    end
end
# Tie-breakers with `/(x::Jabr._ZigVec, B::AbstractMatrix)` above (an adjoint or
# transposed factorization is an `AbstractMatrix`): the factorization error.
function Base.:/(
    B::Jabr._ZigVec,
    D::Union{LA.Adjoint{<:Any,<:LA.Factorization},LA.Transpose{<:Any,<:LA.Factorization}},
)
    return _la_numeric(/, :/, B, D)
end

# ---------------------------------------------------------------------------
# Sparse matrix integration
# ---------------------------------------------------------------------------

const _SparseMat = Jabr.SparseMatrixCSC
# Disambiguate the dense Zig-data `\` methods above against the sparse `\`
# method in Jabr's sparse autodetect layer.
Base.:\(B::_SparseMat, x::Jabr._ZigVec) = Jabr._tri_solve(B, x)
Base.:\(B::_SparseMat, A::_ZigData) = _ldiv_other(B, A)
const _SparseSym = Union{LA.Symmetric{<:Any,<:_SparseMat},LA.Hermitian{<:Any,<:_SparseMat}}
_sparse_sym(A::LA.Symmetric{<:Any,<:_SparseMat}) = Jabr.symmetric(A.data, Symbol(A.uplo))
_sparse_sym(A::LA.Hermitian{<:Any,<:_SparseMat}) = Jabr.hermitian(A.data, Symbol(A.uplo))

LA.cholesky(A::_SparseMat; kwargs...) = Jabr.cholesky(A; kwargs...)
LA.cholesky(A::_SparseSym; kwargs...) = Jabr.cholesky(_sparse_sym(A); kwargs...)
LA.ldlt(A::_SparseMat; kwargs...) = Jabr.ldlt(A; kwargs...)
LA.ldlt(A::_SparseSym; kwargs...) = Jabr.ldlt(_sparse_sym(A); kwargs...)
LA.lu(A::_SparseMat; kwargs...) = Jabr.lu(A; kwargs...)
LA.lu(A::_SparseSym; kwargs...) = Jabr.lu(_sparse_sym(A); kwargs...)
LA.qr(A::_SparseMat; kwargs...) = Jabr.qr(A; kwargs...)
LA.lq(A::_SparseMat; kwargs...) = Jabr.lq(A; kwargs...)
LA.qr(A::_SparseSym; kwargs...) = Jabr.qr(_sparse_sym(A); kwargs...)
LA.lq(A::_SparseSym; kwargs...) = Jabr.lq(_sparse_sym(A); kwargs...)
LA.factorize(A::_SparseMat; kwargs...) = Jabr.factorize(A; kwargs...)
LA.factorize(A::_SparseSym; kwargs...) = Jabr.factorize(_sparse_sym(A); kwargs...)

# In-place solves with Jabr's factors (`LinearAlgebra.ldiv!(F, B)` as
# `Jabr.ldiv!(F, B)`: the solution overwrites `B`).
const _JabrFactor = Union{
    Jabr.AbstractFactorization,
    Jabr.AbstractNativeLinearAlgebra,
    Jabr.LuFactor,
    Jabr.KluFactor,
    Jabr.QrFactor,
    Jabr.SparseAdjointFactor,
    Jabr.SparseTransposeFactor,
    Jabr.FailedSparseFactor,
}
LA.ldiv!(F::_JabrFactor, B::AbstractVecOrMat; kwargs...) = Jabr.ldiv!(F, B; kwargs...)
LA.issuccess(F::_JabrFactor) = Jabr.issuccess(F)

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

# Square factorizations with a determinant (the sparse QR/LQ factors define none).
const _SparseFactorDet = Union{
    Jabr.LuFactor,
    Jabr.KluFactor,
    Jabr.LdltSimplicialFactor,
    Jabr.LdltFactor,
    Jabr.LdltBunchKaufmanFactor,
    Jabr.SimplicialFactor,
    Jabr.AbstractSupernodal,
    Jabr.SparseTriangular,
    Jabr.FailedSparseFactor,
    Jabr.SparseTransposeFactor{<:Any,<:Jabr._SparseDetParent},
    Jabr.SparseAdjointFactor{<:Any,<:Jabr._SparseDetParent},
}
LA.det(F::_SparseFactorDet) = Jabr.det(F)
LA.logabsdet(F::_SparseFactorDet) = Jabr.logabsdet(F)
LA.logdet(F::_SparseFactorDet) = Jabr.logdet(F)

LA.norm(A::_SparseMat, p::Real=2) = Jabr.norm(A, p)
LA.istril(A::_SparseMat, k::Integer=0) = Jabr.istril(A, k)
LA.istriu(A::_SparseMat, k::Integer=0) = Jabr.istriu(A, k)
LA.issymmetric(A::_SparseMat) = Jabr.issymmetric(A)
LA.ishermitian(A::_SparseMat) = Jabr.ishermitian(A)

function LA.mul!(y::AbstractVector, A::_SparseMat, x::AbstractVector, α::Number, β::Number)
    return Jabr.mul!(y, A, x, α, β)
end
LA.mul!(y::AbstractVector, A::_SparseMat, x::AbstractVector) = Jabr.mul!(y, A, x)
# Tie-breaker with the Zig-vector `mul!` above (both forward to `Jabr.mul!`).
function LA.mul!(
    y::Jabr.Zig.LayoutVector, A::_SparseMat, x::AbstractVector, α::Number, β::Number
)
    return Jabr.mul!(y, A, x, α, β)
end

# `A ± λI` stays sparse (the generic `AbstractMatrix` method would return a
# dense `Matrix`, which Jabr's factorizations would then factor densely).
function _sparse_uniform(A::_SparseMat, J::LA.UniformScaling)
    m, n = size(A)
    k = min(m, n)
    return Jabr.SparseMatrixCSC(collect(1:k), collect(1:k), fill(J.λ, k), m, n)
end
Base.:+(A::_SparseMat, J::LA.UniformScaling) = A + _sparse_uniform(A, J)
Base.:+(J::LA.UniformScaling, A::_SparseMat) = _sparse_uniform(A, J) + A
Base.:-(A::_SparseMat, J::LA.UniformScaling) = A - _sparse_uniform(A, J)
Base.:-(J::LA.UniformScaling, A::_SparseMat) = _sparse_uniform(A, J) - A

LA.lmul!(Q::Jabr.SparseQRQ, B::AbstractVecOrMat) = Jabr.lmul!(Q, B)
LA.lmul!(A::Jabr.SparseAdjointQRQ, B::AbstractVecOrMat) = Jabr.lmul!(A, B)
LA.rmul!(B::AbstractVecOrMat, Q::Jabr.SparseQRQ) = Jabr.rmul!(B, Q)
LA.rmul!(B::AbstractVecOrMat, A::Jabr.SparseAdjointQRQ) = Jabr.rmul!(B, A)

const _SparseSymView = Union{
    Jabr.SymmetricView{<:Any,<:_SparseMat},Jabr.HermitianView{<:Any,<:_SparseMat}
}
LA.cholesky(A::_SparseSymView; kwargs...) = Jabr.cholesky(A; kwargs...)
LA.ldlt(A::_SparseSymView; kwargs...) = Jabr.ldlt(A; kwargs...)
LA.lu(A::_SparseSymView; kwargs...) = Jabr.lu(A; kwargs...)
LA.qr(A::_SparseSymView; kwargs...) = Jabr.qr(A; kwargs...)
LA.lq(A::_SparseSymView; kwargs...) = Jabr.lq(A; kwargs...)
LA.factorize(A::_SparseSymView; kwargs...) = Jabr.factorize(A; kwargs...)

end # module JabrLinearAlgebraExt
