# BLAS-level LinearAlgebra-style operations on Jabr's kernels, without
# depending on LinearAlgebra.
#
# `Jabr.mul!`, `Jabr.lmul!`, `Jabr.rmul!`, `Jabr.ldiv!` and `Jabr.rdiv!` follow
# the LinearAlgebra signatures but are Jabr's own functions (not exported, so
# they never clash with LinearAlgebra's); `*`, `\` and `/` are extended for
# Jabr's matrix and view types. Each call inspects the operand structure and
# issues one kernel call:
#
#   dense × dense                          → GEMM
#   symmetric/Hermitian view × dense       → SYMM/HEMM (either side)
#   triangular view × dense                → TRMM (either side)
#   triangular view \ dense, dense / tri   → TRSM
#
# Transposes, `conjview` and complex adjoints are absorbed into the operands
# (no copies). Triangular solves take the direct TRSM path; dense square
# matrices in `\` / `ldiv!` dispatch to the dense factorizations (pivoted
# LDLT for symmetric/Hermitian views, LU otherwise). With LinearAlgebra
# loaded, the package extension makes `LinearAlgebra.mul!` & co. and its
# wrappers (`Transpose`, `Adjoint`, `LowerTriangular`, `Symmetric`,
# `Hermitian`, ...) use these.

# Operand structure: :dense, :tri (triangular) or :sym (symmetric/Hermitian).
_kind(::Any) = :dense
_kind(::TriangularView) = :tri
_kind(::_SymLike) = :sym
_kind(A::ConjView) = _kind(parent(A))

# `(parent, upper, herm, cj)` of a symmetric/Hermitian operand: the matrix is
# `S` (herm = false) or `H` read from triangle `upper` of `parent`, conjugated
# when `cj`.
_sym_parts(A::SymmetricView) = (parent(A), A.upper, false, false)
_sym_parts(A::HermitianView) = (parent(A), A.upper, true, false)
function _sym_parts(A::ConjView)
    P, up, herm, cj = _sym_parts(parent(A))
    return (P, up, herm, !cj)
end

@inline _asmat(x::AbstractVector) = reshape(x, length(x), 1)
@inline _asmat(x::Zig.LayoutVector) = Zig._as_matrix(x)
@inline _asmat(A::AbstractMatrix) = A

# Symmetric operand as the raw argument of the `symm!`/`hemm!` sugar.
function _sym_call!(C, S, D, α, β, side::Symbol)
    P, up, herm, cj = _sym_parts(S)
    Pc = cj ? conjview(P) : P
    if herm
        hemm!(C, Pc, D, α, β; side=side, uplo=up ? :U : :L)
    else
        symm!(C, Pc, D, α, β; side=side, uplo=up ? :U : :L)
    end
    return C
end

# C = α*T*D + β*C (left) or α*D*T + β*C (right) for triangular T.
function _tri_mul!(C, Tm, D, α, β, side::Symbol)
    size(D) == size(C) ||
        throw(DimensionMismatch("mul!: C is $(size(C)), the dense factor is $(size(D))"))
    if iszero(β)
        copyto!(C, D)
        trmm!(Tm, C, α; side=side)
    else
        tmp = copyto!(similar(C), D)
        trmm!(Tm, tmp, α; side=side)
        C .= β .* C .+ tmp
    end
    return C
end

"""
    Jabr.mul!(C, A, B, α=true, β=false) -> C

`C = α * A * B + β * C` on the Jabr kernels (LinearAlgebra's 5-argument
`mul!` contract). `A`/`B` may be dense matrices (any layout matrix, `Matrix`,
strided views), their `transpose`/`adjoint`/`conjview`, or the structured
views `lower`/`upper`/`unitlower`/`unitupper` (TRMM) and `symmetric`/
`hermitian` (SYMM/HEMM), and the packed [`PackedSymmetric`](@ref),
[`PackedHermitian`](@ref) and [`PackedTriangular`](@ref) matrices (SPMV/
HPMV/TPMV per column). Vectors are treated as one-column matrices. When
both factors are structured, `B` is materialized first. `C` must not alias
`A` or `B`.
"""
function mul!(
    C::AbstractVecOrMat, A::AbstractVecOrMat, B::AbstractVecOrMat, α::Number, β::Number
)
    _check_mul_dims(C, A, B)
    _check_zig_args(C, A, B)
    (Base.mightalias(C, A) || Base.mightalias(C, B)) &&
        throw(ArgumentError("output matrix must not be aliased with input matrix"))
    T = eltype(C)
    # Dense matrix times vector: GEMV directly, without reshaping the vectors.
    if C isa AbstractVector &&
        B isa AbstractVector &&
        A isa AbstractMatrix &&
        _kind(A) === :dense &&
        !iszero(α)
        # conj(A) * x on Zig: the Zig kernel conjugates (no copy).
        Av, cj = A, false
        if A isa ConjView && _on_zig(A) && eltype(A) === T
            r = _operand(A)
            r === nothing || ((Av, cj) = r)
        end
        eltype(Av) === T || (Av = _with_eltype(T, Av))
        Bv = eltype(B) === T ? B : copyto!(similar(B, T, (length(B),)), B)
        args = (C, Av, size(Av, 1), size(Av, 2), Bv, T(α), T(β), false, cj, -1, -1)
        if _any_on_zig(C, Av, Bv)
            BLAS._l2_zig(Val(:gemv), args...)
        else
            BLAS._l2_julia(Val(:gemv), args...)
        end
        return C
    end
    Cm, Am, Bm = _asmat(C), _asmat(A), _asmat(B)
    # Strong zero: with α == 0 the factors are not read (NaNs do not leak).
    if iszero(α)
        if _on_zig(C) && !iszero(β) && !isone(β)
            BLAS.scal!(β, C)  # the Zig kernel (β = 0 is a plain zero fill)
        else
            _scale_full_generic!(Cm, β)
        end
        return C
    end
    # Mixed element types (e.g. complex C, real A): promote the factors.
    eltype(Am) === T || (Am = _with_eltype(T, Am))
    eltype(Bm) === T || (Bm = _with_eltype(T, Bm))
    ka, kb = _kind(Am), _kind(Bm)
    if ka === :dense && kb === :dense
        gemm!(Cm, Am, Bm, α, β)
    elseif ka === :sym && kb === :dense
        _sym_call!(Cm, Am, Bm, α, β, :L)
    elseif ka === :dense && kb === :sym
        _sym_call!(Cm, Bm, Am, α, β, :R)
    elseif ka === :tri && kb === :dense
        _tri_mul!(Cm, Am, Bm, α, β, :L)
    elseif ka === :dense && kb === :tri
        _tri_mul!(Cm, Bm, Am, α, β, :R)
    elseif ka === :psym && kb === :dense
        _pk_symm!(Cm, Am, Bm, α, β, true)
    elseif ka === :dense && kb === :psym
        _pk_symm!(Cm, Bm, Am, α, β, false)
    elseif ka === :ptri && kb === :dense
        _pk_trimul!(Cm, Am, Bm, α, β, true)
    elseif ka === :dense && kb === :ptri
        _pk_trimul!(Cm, Bm, Am, α, β, false)
    else
        # Both factors structured: materialize the right one.
        mul!(Cm, Am, _materialize(Bm), α, β)
    end
    return C
end
function mul!(C::AbstractVecOrMat, A::AbstractVecOrMat, B::AbstractVecOrMat)
    return mul!(C, A, B, true, false)
end

# LinearAlgebra's error messages for incompatible shapes.
function _check_mul_dims(A, B)
    ka = size(A, 2)
    kb = size(B, 1)
    ka == kb || throw(
        DimensionMismatch(
            "incompatible dimensions for matrix multiplication: tried to multiply a matrix of size $(size(A)) with a matrix of size $(size(B)). The second dimension of the first matrix: $ka, does not match the first dimension of the second matrix: $kb.",
        ),
    )
    return nothing
end
function _check_mul_dims(C, A, B)
    _check_mul_dims(A, B)
    want = B isa AbstractVector ? (size(A, 1),) : (size(A, 1), size(B, 2))
    sc = C isa AbstractVector ? (length(C),) : size(C)
    (
        sc == want ||
        (C isa AbstractMatrix && B isa AbstractVector && size(C) == (want[1], 1))
    ) || throw(
        DimensionMismatch(
            "incompatible destination size: the destination $(C isa AbstractVector ? "vector" : "matrix") of size $(size(C)) is incompatible with the product of a matrix of size $(size(A)) and a $(B isa AbstractVector ? "vector" : "matrix") of size $(size(B)). The destination must be of size $want.",
        ),
    )
    return nothing
end

# A dense copy of a structured operand, in its family.
function _materialize(A::AbstractMatrix{T}) where {T}
    src = _family_src(A)
    return copyto!(
        src === nothing ? Matrix{T}(undef, size(A)) : similar(src, T, size(A)), A
    )
end

# A triangular operand (any `_kind` :tri/:ptri, including transposes and
# adjoints) with element type `T`: unchanged when it already has it,
# otherwise a dense copy of its value (in `A`'s family, so the same backend
# runs) wrapped in `upper`/`lower`, with an explicit diagonal so
# unit-diagonal operands stay exact.
function _tri_eltype(::Type{T}, A::AbstractMatrix) where {T}
    eltype(A) === T && return A
    src = _family_src(A)
    M = copyto!(src === nothing ? Matrix{T}(undef, size(A)) : similar(src, T, size(A)), A)
    n = size(M, 1)
    up = all(iszero(M[i, j]) for j in 1:n for i in (j + 1):n)
    return up ? upper(M) : lower(M)
end
_tri_eltype_for(B, A) = _kind(A) in (:tri, :ptri) ? _tri_eltype(eltype(B), A) : A

"""
    Jabr.lmul!(A, B) -> B

`B = A * B` in place. A triangular `A` (`lower(L)`, `upper(U)`, ... or their
transposes/adjoints) uses TRMM without allocating; any other `A` copies `B`
once and calls [`Jabr.mul!`](@ref).
"""
function lmul!(A::AbstractMatrix, B::AbstractVecOrMat)
    _check_zig_args(A, B)
    Bm = _asmat(B)
    A = _tri_eltype_for(B, A)
    if _kind(A) === :ptri
        _pk_trmm!(Bm, A, true, true, false)
    elseif _kind(A) === :tri
        trmm!(A, Bm; side=:L)
    else
        tmp = copy(Bm)
        mul!(Bm, A, tmp, true, false)
    end
    return B
end

"""
    Jabr.rmul!(A, B) -> A

`A = A * B` in place (TRMM for a triangular `B`, otherwise one copy of `A`
and [`Jabr.mul!`](@ref)).
"""
function rmul!(A::AbstractMatrix, B::AbstractMatrix)
    _check_zig_args(A, B)
    B = _tri_eltype_for(A, B)
    if _kind(B) === :ptri
        _pk_trmm!(A, B, true, false, false)
    elseif _kind(B) === :tri
        trmm!(B, A; side=:R)
    else
        tmp = copy(A)
        mul!(A, tmp, B, true, false)
    end
    return A
end

@noinline _need_tri(f) = throw(
    ArgumentError(
        "Jabr.$f supports triangular factors (lower/upper/unitlower/unitupper views, PackedTriangular, or LinearAlgebra triangular wrappers) via TRSM/TPSV; factorize general matrices first",
    ),
)

"""
    Jabr.ldiv!(A, B) -> B
    Jabr.ldiv!(Y, A, B) -> Y

Solve `A * X = B` in place: TRSM for a triangular `A`, and an internal dense
LU/LDLᵀ factorization for a general dense `A`. The 3-argument form writes the
solution to `Y`.
"""
function ldiv!(A::AbstractMatrix, B::AbstractVecOrMat)
    _check_zig_args(A, B)
    A = _tri_eltype_for(B, A)
    k = _kind(A)
    if k === :ptri
        _pk_trmm!(_asmat(B), A, true, true, true)
        return B
    elseif k === :tri
        trsm!(A, _asmat(B); side=:L)
        return B
    end
    X = _dense_solve(A, B)
    copyto!(B, X)
    return B
end
ldiv!(Y::AbstractVecOrMat, A::AbstractMatrix, B::AbstractVecOrMat) = ldiv!(A, copyto!(Y, B))

"""
    Jabr.rdiv!(A, B) -> A

Solve `X * B = A` in place (TRSM) for a triangular `B`.
"""
function rdiv!(A::AbstractMatrix, B::AbstractMatrix)
    _check_zig_args(A, B)
    B = _tri_eltype_for(A, B)
    k = _kind(B)
    if k === :ptri
        _pk_trmm!(A, B, true, false, true)
    else
        k === :tri || _need_tri("rdiv!")
        trsm!(B, A; side=:R)
    end
    return A
end

# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

const _JabrMat = Union{
    AbstractLayoutMatrix,
    ConjView,
    TriangularView,
    SymmetricView,
    HermitianView,
    AbstractPackedMatrix,
    # Views of Zig matrices that aren't Zig matrices themselves (e.g.
    # `view(Z, :, [2, 1])`): Jabr's methods run them on Zig or throw.
    SubArray{<:Any,2,<:Zig.LayoutMatrix},
}

# Zig data: Zig matrices and Jabr views of them, nested up to three deep
# (deeper nestings take no kernel). The extensions use it for Zig data on
# the other side of LinearAlgebra's `\` and `/`, so that views of other data
# keep their dispatch. `_ZigOrView` also has views of other data (at any
# depth; `_zigtype` tells from the type whether the data is Zig's), for
# LinearAlgebra's wrapper constructors and matrix functions.
const _ZigSub = SubArray{<:Any,2,<:Zig.LayoutMatrix}
const _JabrView = Union{ConjView,TriangularView,SymmetricView,HermitianView}
const _ZigBase = Union{
    Zig.LayoutMatrix,Zig.PackedSymmetric,Zig.PackedHermitian,Zig.PackedTriangular,_ZigSub
}
function _views_of(M)
    return Union{
        ConjView{<:Any,<:M},
        TriangularView{<:Any,<:M},
        SymmetricView{<:Any,<:M},
        HermitianView{<:Any,<:M},
    }
end
const _ZigData = let D = _ZigBase
    for _ in 1:3
        D = Union{D,_views_of(D)}
    end
    D
end
const _ZigOrView = Union{_ZigBase,_JabrView}
# Zig vectors and 1-D views of Zig arrays.
const _ZigVec = Union{
    Zig.LayoutVector,SubArray{<:Any,1,<:Union{Zig.LayoutVector,Zig.LayoutMatrix}}
}
_zigtype(::Type) = false
function _zigtype(
    ::Type{
        <:Union{
            Zig.LayoutMatrix,
            Zig.PackedSymmetric,
            Zig.PackedHermitian,
            Zig.PackedTriangular,
            _ZigSub,
        },
    },
)
    return true
end
_zigtype(::Type{V}) where {V<:_JabrView} = _zigtype(fieldtype(V, :parent))

# `B \ A` and `A / B` with Zig data `A` on the other side of a divisor `B`
# Jabr doesn't own: Jabr's solve (Zig kernels or an `ArgumentError`) for Zig
# data, else the method that applies without these (`invoke`).
function _ldiv_other(B, A)
    _zigtype(typeof(A)) && return _tri_solve(B, A)
    return invoke(\, Tuple{typeof(B),AbstractMatrix}, B, A)
end
function _rdiv_other(A, B)
    _zigtype(typeof(A)) && return _tri_rsolve(A, B)
    return invoke(/, Tuple{AbstractMatrix,typeof(B)}, A, B)
end

# The layout matrix whose family (and layout) a result inherits, if any.
_family_src(A::AbstractLayoutMatrix) = A
function _family_src(A::Union{ConjView,TriangularView,SymmetricView,HermitianView})
    return _family_src(parent(A))
end
_family_src(P::AbstractPackedMatrix) = _pk_proto(P)
_family_src(x::Zig.LayoutVector) = x
# Views and reshapes of Zig arrays stay on Zig (results, factorization
# copies); those of other arrays keep their previous (plain) results.
function _family_src(x::Union{SubArray,Base.ReshapedArray})
    s = _family_src(parent(x))
    return s isa Union{Zig.LayoutMatrix,Zig.LayoutVector} ? s : nothing
end
_family_src(::Any) = nothing

function _result(A, B, ::Type{T}, m::Int, n::Int) where {T}
    src = _family_src(A)
    src === nothing && (src = _family_src(B))
    return src === nothing ? Matrix{T}(undef, m, n) : similar(src, T, (m, n))
end
# A result vector of length `m` in the family of `A` or `x`.
function _result_vec(A, x, ::Type{T}, m::Int) where {T}
    src = _family_src(A)
    src === nothing && (src = _family_src(x))
    return src === nothing ? Vector{T}(undef, m) : similar(src, T, (m,))
end

# `A` with element type `T`: unchanged, or a dense copy in `A`'s family (a
# Zig operand stays on Zig; a Zig type the library lacks throws).
@inline function _with_eltype(::Type{T}, A::AbstractMatrix) where {T}
    eltype(A) === T && return A
    src = _family_src(A)
    return copyto!(
        src === nothing ? Matrix{T}(undef, size(A)) : similar(src, T, size(A)), A
    )
end

function _mul_alloc(A::AbstractMatrix, B::AbstractMatrix)
    _check_mul_dims(A, B)
    _check_zig_args(A, B)  # before any promotion
    T = promote_type(eltype(A), eltype(B))
    C = _result(A, B, T, size(A, 1), size(B, 2))
    return mul!(C, _with_eltype(T, A), _with_eltype(T, B), true, false)
end

"""
    A * B

Product on the Jabr kernels when either factor is a Jabr layout matrix or
view (GEMM, SYMM/HEMM or TRMM as appropriate). The result is a new layout
matrix of the first Jabr factor's family and layout (a `Matrix` when only
views of plain arrays are involved).
"""
Base.:*(A::_JabrMat, B::_JabrMat) = _mul_alloc(A, B)
Base.:*(A::_JabrMat, B::AbstractMatrix) = _mul_alloc(A, B)
Base.:*(A::AbstractMatrix, B::_JabrMat) = _mul_alloc(A, B)
Base.:*(A::_JabrMat, x::AbstractVector) = _mul_vec(A, x)

function _mul_vec(A::AbstractMatrix, x::AbstractVector)
    _check_mul_dims(A, x)
    _check_zig_args(A, x)
    T = promote_type(eltype(A), eltype(x))
    y = _result_vec(A, x, T, size(A, 1))
    mul!(y, A, x, true, false)
    return y
end

"""
    A \\ B

Triangular solve (TRSM) for a triangular Jabr view `A`; for a general dense
Jabr matrix `A` this factors `A` (`ldlt` for symmetric/Hermitian views, `lu`
otherwise) and solves. The result has `B`'s shape (a `Vector` for a vector
`B`).
"""
Base.:\(A::_JabrMat, B::AbstractVecOrMat) = _tri_solve(A, B)

# Element type of a solve with operands of (promoted) type `T0`: the
# division type, like LinearAlgebra (Int -> Float64, Rational stays Rational),
# so integer systems do not hit `InexactError`. An abstract type is kept.
function _solve_type(::Type{T0}) where {T0}
    return isconcretetype(T0) ? typeof(zero(T0) / oneunit(T0)) : T0
end

function _tri_solve(A::AbstractMatrix, B::AbstractVecOrMat)
    _check_zig_args(A, B)  # before any promotion
    k = _kind(A)
    if k === :tri || k === :ptri
        size(A, 1) == size(B, 1) ||
            throw(DimensionMismatch("A has size $(size(A)), B has size $(size(B))"))
        T = _solve_type(promote_type(eltype(A), eltype(B)))
        X = if B isa AbstractVector
            _result_vec(A, B, T, length(B))
        else
            _result(A, B, T, size(B, 1), size(B, 2))
        end
        copyto!(X, B)
        return ldiv!(_tri_eltype(T, A), X)
    end
    return _dense_solve(A, B)
end

"""
    B / A

`B * inv(A)` by a right triangular solve (TRSM) for a triangular Jabr view `A`.
With LinearAlgebra loaded, any other square `A` is solved densely as
`(Aᵀ \\ Bᵀ)ᵀ` (see `A \\ B`); the result has `B`'s family and layout (`A`'s
when `B` is a plain matrix).
"""
Base.:/(B::AbstractMatrix, A::_JabrMat) = _tri_rsolve(B, A)

# Dense right division; the LinearAlgebra extension, which has `transpose`,
# adds the method for matrices.
_dense_rsolve(B, A) = _need_tri("/")

function _tri_rsolve(B::AbstractMatrix, A::AbstractMatrix)
    _check_zig_args(B, A)
    _kind(A) in (:tri, :ptri) || return _dense_rsolve(B, A)
    size(B, 2) == size(A, 1) ||
        throw(DimensionMismatch("B has size $(size(B)), A has size $(size(A))"))
    T = _solve_type(promote_type(eltype(A), eltype(B)))
    X = _result(B, A, T, size(B, 1), size(B, 2))
    copyto!(X, B)
    return rdiv!(X, _tri_eltype(T, A))
end
