# Operations on packed matrices (types in `packed.jl`).
#
#   * AbstractMatrix interface: logical `getindex` (mirrored/conjugated or
#     zero outside the stored triangle), `setindex!` on the stored triangle;
#   * zero-copy `transpose` (flips packing order and triangle), `adjoint`
#     (Hermitian: itself; otherwise a `conjview` of the transpose);
#   * `Jabr.mul!`, `lmul!`, `rmul!`, `ldiv!`, `rdiv!`, `*`, `\`, `/` with any
#     other operand: packed × dense runs one level-2 kernel per column (SPMV/
#     HPMV, TPMV, TPSV), on the Zig kernels for `Zig.Packed*` and the Julia
#     kernels for `Julia.Packed*`;
#   * [`rankupdate!`](@ref) (SPR/HPR/SPR2/HPR2).

Base.size(P::AbstractPackedMatrix) = (P.n, P.n)
Base.IndexStyle(::Type{<:AbstractPackedMatrix}) = IndexCartesian()

"""
    storage(P::AbstractPackedMatrix) -> AbstractVector

The packed elements of `P` (a view of its memory, `packedlength(P.n)` long).
"""
function storage(P::AbstractPackedMatrix)
    return view(P.mem, (P.offset + 1):(P.offset + packedlength(P.n)))
end
Base.dataids(P::AbstractPackedMatrix) = Base.dataids(P.mem)

function _checksquare_pk(A)
    return (
        size(A, 1) == size(A, 2) ||
            throw(DimensionMismatch("matrix is not square: dimensions are $(size(A))"));
        size(A, 1)
    )
end

@inline _pk_stored(P::AbstractPackedMatrix, i::Int, j::Int) = P.upper ? i <= j : i >= j

# 1-based position of stored element (i, j) in the packed vector.
@inline function _pk_index(P::AbstractPackedMatrix{T,L}, i::Int, j::Int) where {T,L}
    r, c, u = L === ColMajor ? (i, j, P.upper) : (j, i, !P.upper)
    return u ? r + ((c * (c - 1)) >> 1) : r + (((c - 1) * (2 * P.n - c)) >> 1)
end
@inline _pk_load(P, i, j) = @inbounds P.mem[P.offset + _pk_index(P, i, j)]

Base.@propagate_inbounds function Base.getindex(P::AbstractPackedSymmetric, i::Int, j::Int)
    @boundscheck checkbounds(P, i, j)
    return _pk_stored(P, i, j) ? _pk_load(P, i, j) : _pk_load(P, j, i)
end
Base.@propagate_inbounds function Base.getindex(P::AbstractPackedHermitian, i::Int, j::Int)
    @boundscheck checkbounds(P, i, j)
    i == j && return _realpart_pk(_pk_load(P, i, i))
    return _pk_stored(P, i, j) ? _pk_load(P, i, j) : conj(_pk_load(P, j, i))
end
Base.@propagate_inbounds function Base.getindex(
    P::AbstractPackedTriangular{T}, i::Int, j::Int
) where {T}
    @boundscheck checkbounds(P, i, j)
    i == j && P.unit && return oneunit(T)
    return _pk_stored(P, i, j) ? _pk_load(P, i, j) : zero(T)
end
_realpart_pk(x::Complex) = complex(real(x), zero(real(x)))
_realpart_pk(x) = x

Base.@propagate_inbounds function Base.setindex!(P::AbstractPackedMatrix, v, i::Int, j::Int)
    @boundscheck checkbounds(P, i, j)
    if !_pk_stored(P, i, j) || (P isa AbstractPackedTriangular && P.unit && i == j)
        throw(
            ArgumentError(
                "cannot set index ($i, $j) outside the stored triangle of a $(nameof(typeof(P)))",
            ),
        )
    end
    # A Hermitian diagonal is read as real; storing a nonreal value would
    # silently drop its imaginary part (LinearAlgebra's `Hermitian` throws too).
    P isa AbstractPackedHermitian &&
        i == j &&
        !isreal(v) &&
        throw(
            ArgumentError(
                "cannot set diagonal entry ($i, $i) of a $(nameof(typeof(P))) to the nonreal value $v",
            ),
        )
    @inbounds P.mem[P.offset + _pk_index(P, i, j)] = v
    return P
end

function _pack!(P::AbstractPackedMatrix, A::AbstractMatrix)
    size(A) == size(P) ||
        throw(DimensionMismatch("cannot pack a $(size(A)) matrix into $(size(P))"))
    n = P.n
    @inbounds for j in 1:n, i in (P.upper ? (1:j) : (j:n))
        P.mem[P.offset + _pk_index(P, i, j)] = A[i, j]
    end
    return P
end

function Base.copy(P::AbstractPackedMatrix{T,L}) where {T,L}
    return _pk_wrap(
        P,
        L,
        copyto!(Memory{T}(undef, packedlength(P.n)), storage(P)),
        0,
        P.n,
        P.upper,
        P isa AbstractPackedTriangular && P.unit,
    )
end

# Row packing of triangle `u` == column packing of triangle `!u` of the
# transpose, so the transpose is the same memory with both flipped.
function Base.transpose(P::AbstractPackedMatrix{T,L}) where {T,L}
    return _pk_wrap(
        P,
        _flip(L),
        P.mem,
        P.offset,
        P.n,
        !P.upper,
        P isa AbstractPackedTriangular && P.unit,
    )
end
Base.adjoint(P::AbstractPackedHermitian) = P
Base.adjoint(P::AbstractPackedMatrix{<:Real}) = transpose(P)
Base.adjoint(P::AbstractPackedMatrix) = conjview(transpose(P))

# ---------------------------------------------------------------------------
# Kernel arguments
# ---------------------------------------------------------------------------

# Normalized packed operand: (P, cj) with the value `cj ? conj.(P) : P`.
# The extension adds LinearAlgebra's Transpose/Adjoint.
_pk_parts(P::AbstractPackedMatrix) = (P, false)
function _pk_parts(A::ConjView)
    P, c = _pk_parts(parent(A))
    return (P, !c)
end

_kind(::Union{AbstractPackedSymmetric,AbstractPackedHermitian}) = :psym
_kind(::AbstractPackedTriangular) = :ptri

# Level-2 kernel arguments (column-packed storage of triangle `upper`, read
# transposed for a row-packed triangular matrix, conjugated when `cj`).
function _pk_args(P::AbstractPackedMatrix{T,L}, cj::Bool) where {T,L}
    col = L === ColMajor
    up = P.upper == col
    tr = !col && P isa AbstractPackedTriangular
    c = (!col && P isa AbstractPackedHermitian) ? !cj : cj
    unit = P isa AbstractPackedTriangular && P.unit
    return (storage(P), P.n, up, tr, c, unit)
end

# Zig packed matrices always take the Zig kernels; without a library the
# call reports how to build it rather than running Julia silently.
_pk_zig(P) = _pk_family(P) === :Zig && (Zig._load(); true)

# One column (or row) of a matrix as a vector, for the Julia column sweeps.
struct _Line{T,M<:AbstractMatrix{T}} <: AbstractVector{T}
    M::M
    k::Int
    col::Bool
end
Base.size(v::_Line) = (v.col ? size(v.M, 1) : size(v.M, 2),)
Base.@propagate_inbounds Base.getindex(v::_Line, i::Int) = v.col ? v.M[i, v.k] : v.M[v.k, i]
Base.@propagate_inbounds Base.setindex!(v::_Line, x, i::Int) =
    (v.col ? (v.M[i, v.k] = x) : (v.M[v.k, i] = x); v)

# Dense operand without conjugation (materialized when needed).
function _pk_dense(D::AbstractMatrix{T}) where {T}
    r = _operand(D)
    r !== nothing && !r[2] && return r[1]
    return copyto!(Matrix{T}(undef, size(D)), D)
end

# C = a*S*D + b*C (left) or a*D*S + b*C for packed symmetric/Hermitian S.
function _pk_symm!(C::AbstractMatrix{T}, S, D::AbstractMatrix, a, b, left::Bool) where {T}
    P, cj = _pk_parts(S)
    n = P.n
    (left ? size(C, 1) : size(C, 2)) == n && size(D) == size(C) || throw(
        DimensionMismatch(
            "mul!: C is $(size(C)), the packed factor is $(size(P)), the dense factor is $(size(D))",
        ),
    )
    AP, _, up, _, c, _ = _pk_args(P, cj)
    herm = P isa AbstractPackedHermitian
    Dm = _pk_dense(D)
    if _pk_zig(P)
        # Zig packed matrices run only the Zig kernels.
        Cd = _output(C)
        Cd !== nothing &&
            Zig._spmm!(Cd, AP, n, up, herm, c, Dm, T(a), T(b), left) &&
            return C
        Zig._no_kernel("packed product", P, C, D)
    end
    S12 = JuliaBlas12._Packed(AP, n, up)
    # Right side: rows r of C: rᵀ = a * Sᵀ * dᵀ, with Sᵀ = S and Hᵀ = conj(H).
    c2 = left ? c : xor(c, herm)
    for k in 1:(left ? size(C, 2) : size(C, 1))
        JuliaBlas12.symv!(
            _Line(C, k, left), S12, n, up, herm, _Line(Dm, k, left), T(a), T(b), c2
        )
    end
    return C
end

# X = a*op(T)*X / a*X*op(T) (or the in-place solve) for packed triangular T.
function _pk_trmm!(X::AbstractMatrix{T}, Tm, a, left::Bool, solve::Bool) where {T}
    P, cj = _pk_parts(Tm)
    n = P.n
    (left ? size(X, 1) : size(X, 2)) == n || throw(
        DimensionMismatch(
            "the packed triangular factor is $(size(P)), the other is $(size(X))"
        ),
    )
    AP, _, up, tr, c, unit = _pk_args(P, cj)
    if _pk_zig(P)
        Xd = _output(X)
        Xd !== nothing &&
            Zig._tpmm!(Xd, AP, n, up, tr, c, unit, T(a), left, solve) &&
            return X
        Zig._no_kernel(solve ? "packed solve" : "packed product", P, X)
    end
    S12 = JuliaBlas12._Packed(AP, n, up)
    t2 = left ? tr : !tr
    for k in 1:(left ? size(X, 2) : size(X, 1))
        v = _Line(X, k, left)
        if solve
            isone(a) || JuliaBlas12.scal!(T(a), v)
            JuliaBlas12.trsv!(S12, n, up, t2, c, unit, v)
        else
            JuliaBlas12.trmv!(S12, n, up, t2, c, unit, v)
            isone(a) || JuliaBlas12.scal!(T(a), v)
        end
    end
    return X
end

# C = a*T*D + b*C (left) or a*D*T + b*C for packed triangular T.
function _pk_trimul!(C::AbstractMatrix, Tm, D::AbstractMatrix, a, b, left::Bool)
    size(D) == size(C) ||
        throw(DimensionMismatch("mul!: C is $(size(C)), the dense factor is $(size(D))"))
    if iszero(b)
        copyto!(C, D)
        _pk_trmm!(C, Tm, a, left, false)
    else
        tmp = copyto!(similar(C), D)
        _pk_trmm!(tmp, Tm, a, left, false)
        C .= b .* C .+ tmp
    end
    return C
end

# ---------------------------------------------------------------------------
# Rank updates
# ---------------------------------------------------------------------------

# Conjugated copy in the vector's family (a Zig vector stays Zig).
_conj_copy(x::AbstractVector) = map!(conj, similar(x), x)

"""
    rankupdate!(P, x, α=1) -> P
    rankupdate!(P, x, y, α=1) -> P

Rank-1 update `P = α*x*xᵀ + P` (`PackedSymmetric`) or `P = α*x*xᴴ + P`
(`PackedHermitian`, real `α`), or the rank-2 update `α*x*yᵀ + α*y*xᵀ`
(`α*x*yᴴ + conj(α)*y*xᴴ`), touching only the stored triangle (SPR/HPR/
SPR2/HPR2 on the matrix's backend).
"""
function rankupdate!(
    P::Union{AbstractPackedSymmetric{T},AbstractPackedHermitian{T}},
    x::AbstractVector,
    α::Number=true,
) where {T}
    return _pk_rank!(P, x, nothing, α)
end
function rankupdate!(
    P::Union{AbstractPackedSymmetric{T},AbstractPackedHermitian{T}},
    x::AbstractVector,
    y::AbstractVector,
    α::Number=true,
) where {T}
    return _pk_rank!(P, x, y, α)
end

function _pk_rank!(P::AbstractPackedMatrix{T}, x, y, α) where {T}
    _check_zig_args(P, x, y)
    length(x) == P.n && (y === nothing || length(y) == P.n) || throw(
        DimensionMismatch("rankupdate!: P is $(size(P)), vectors must have length $(P.n)"),
    )
    herm = P isa AbstractPackedHermitian
    herm &&
        y === nothing &&
        !isreal(α) &&
        throw(DomainError(α, "α must be real for a Hermitian rank-1 update"))
    AP, n, up, _, c, _ = _pk_args(P, false)
    # Row-packed Hermitian storage holds conj(P): update it with conjugates.
    xx = c ? _conj_copy(x) : x
    yy = y === nothing ? nothing : (c ? _conj_copy(y) : y)
    a = T(c ? conj(α) : α)
    l2 = _pk_zig(P) ? BLAS._l2_zig : BLAS._l2_julia
    if yy === nothing
        l2(Val(:syr), AP, n, up, herm, xx, a, true)
    else
        l2(Val(:syr2), AP, n, up, herm, xx, yy, a, true)
    end
    return P
end
