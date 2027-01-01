# Automatic structure detection for `factorize`, `\`, and `ldiv!` on the native
# sparse types, mirroring LinearAlgebra's dense `\` / `factorize` logic:
#
#   square:
#     diagonal      → elementwise solve
#     lower/upper   → sparse triangular solve
#     Hermitian/sym → ldlt(:bunch_kaufman)
#     otherwise     → lu
#   rectangular     → qr (least squares)

# --- sparse triangular solves ------------------------------------------------

function _sparse_diagonal(A::SparseMatrixCSC)
    A.dense && return _diag_of(A)
    T = eltype(A)
    d = fill!(Vector{T}(undef, A.n), zero(T))
    @inbounds for j in 1:(A.n)
        for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            if A.rowval[p] == j
                d[j] = A.nzval[p]
                break
            end
        end # COV_EXCL_LINE
    end
    return d
end

# Forward substitution L x = b (L lower-triangular, non-unit diagonal).
function _solve_lower!(L::SparseMatrixCSC, b::AbstractVector)
    L = _csc_form(L)
    n = L.n
    _check_rhs_rows(n, b)
    Lp = L.colptr
    Li = L.rowval
    Lx = L.nzval
    @inbounds for j in 1:n
        q = Lp[j]
        (q <= Lp[j + 1] - 1 && Li[q] == j && !iszero(Lx[q])) || throw(SingularException(j))
        bj = b[j] / Lx[q]
        b[j] = bj
        for p in (q + 1):(Lp[j + 1] - 1)
            b[Li[p]] -= Lx[p] * bj
        end
    end
    return b
end

# In-place triangular solves throw `SingularException` before the right-hand
# side is modified (the substitutions detect a zero pivot only on reaching it,
# leaving `b`, or the earlier columns of `B`, overwritten).
function _check_tri_nonsingular(C::SparseMatrixCSC, lower::Bool)
    cp = C.colptr
    rv = C.rowval
    nz = C.nzval
    @inbounds for j in 1:(C.n)
        lo = cp[j]
        hi = cp[j + 1] - 1
        q = lower ? lo : hi
        (lo <= hi && rv[q] == j && !iszero(nz[q])) || throw(SingularException(j))
    end
    return nothing
end

# Backward substitution U x = b (U upper-triangular, non-unit diagonal).
function _solve_upper!(U::SparseMatrixCSC, b::AbstractVector)
    U = _csc_form(U)
    n = U.n
    _check_rhs_rows(n, b)
    Up = U.colptr
    Ui = U.rowval
    Ux = U.nzval
    @inbounds for j in n:-1:1
        ql = Up[j + 1] - 1
        (ql >= Up[j] && Ui[ql] == j && !iszero(Ux[ql])) || throw(SingularException(j))
        bj = b[j] / Ux[ql]
        b[j] = bj
        for q in Up[j]:(ql - 1)
            b[Ui[q]] -= Ux[q] * bj
        end
    end
    return b
end

# Solve `Aᴴ x = b` (`cj = true`) or `Aᵀ x = b` (`cj = false`) for a sparse
# triangular `A` in O(nnz), as dot products with the columns of `A`: `Lᴴ` is
# upper triangular (backward), `Uᴴ` lower triangular (forward).
function _solve_tri_adj!(A::SparseMatrixCSC, b::AbstractVector, upper::Bool, cj::Bool)
    A = _csc_form(A)
    n = A.n
    _check_rhs_rows(n, b)
    Ap = A.colptr
    Ai = A.rowval
    Ax = A.nzval
    @inbounds for j in (upper ? (1:n) : (n:-1:1))
        # the diagonal is the last entry of an upper column, the first of a lower one
        q = upper ? Ap[j + 1] - 1 : Ap[j]
        (Ap[j] <= q <= Ap[j + 1] - 1 && Ai[q] == j && !iszero(Ax[q])) ||
            throw(SingularException(j))
        s = zero(eltype(b))
        for p in (upper ? (Ap[j]:(q - 1)) : ((q + 1):(Ap[j + 1] - 1)))
            s += _cj(Ax[p], cj) * b[Ai[p]]
        end
        b[j] = (b[j] - s) / _cj(Ax[q], cj)
    end
    return b
end

# --- lightweight triangular factor wrapper ------------------------------------

struct SparseTriangular{T} <: AbstractFactorization{T}
    data::SparseMatrixCSC{T}
    upper::Bool
end

Base.size(F::SparseTriangular) = size(F.data)
Base.eltype(::Type{<:SparseTriangular{T}}) where {T} = T
Base.size(F::SparseTriangular, d::Integer) = size(F.data, d)
"""
    perm(F) -> Vector{Int}

The permutation associated with a factorization `F` (identity for a
`SparseTriangular` factor, which carries no fill-reducing permutation).
"""
perm(F::SparseTriangular) = collect(1:size(F.data, 1))

# As the `ldiv!(::SparseMatrixCSC, b)` triangular path: a singular factor
# (`factorize` of a singular triangular matrix) throws `SingularException`
# before `b` (or any column of `B`) is modified.
function ldiv!(F::SparseTriangular, b::AbstractVector)
    C = _csc_form(F.data)
    _check_rhs_rows(C.n, b)
    _check_tri_nonsingular(C, !F.upper)
    F.upper ? _solve_upper!(C, b) : _solve_lower!(C, b)
    return b
end

function ldiv!(F::SparseTriangular, B::AbstractMatrix)
    C = _csc_form(F.data)
    _check_rhs_rows(C.n, B)
    _check_tri_nonsingular(C, !F.upper)
    for c in axes(B, 2)
        F.upper ? _solve_upper!(C, view(B, :, c)) : _solve_lower!(C, view(B, :, c))
    end
    return B
end

Base.:\(F::SparseTriangular, b::AbstractVecOrMat) = ldiv!(F, _promote_rhs(F, b))

# Disambiguate against the LinearAlgebra generic `\(::Factorization{T},
# ::Union{Array{Complex{T},1},Array{Complex{T},2}})` (Aqua method ambiguity).
function Base.:\(
    F::SparseTriangular{T}, B::Union{Array{Complex{T},1},Array{Complex{T},2}}
) where {T<:Union{Float32,Float64}}
    return ldiv!(F, _promote_rhs(F, B))
end

Base.Matrix(F::SparseTriangular) = Matrix(F.data)

# `F' \ b` and `transpose(F) \ b` solve with the stored triangle (`Aᴴ`, `Aᵀ`).
Base.adjoint(F::SparseTriangular) = SparseAdjointFactor(F)
Base.transpose(F::SparseTriangular) = SparseTransposeFactor(F)
for (W, cj) in ((:SparseAdjointFactor, true), (:SparseTransposeFactor, false))
    @eval begin
        function ldiv!(A::$W{<:Any,<:SparseTriangular}, b::AbstractVector)
            F = A.parent
            return _solve_tri_adj!(F.data, b, F.upper, $cj)
        end
        function ldiv!(A::$W{<:Any,<:SparseTriangular}, B::AbstractMatrix)
            _check_rhs_rows(size(A, 1), B)
            for c in axes(B, 2)
                ldiv!(A, view(B, :, c))
            end
            return B
        end
        function Base.:\(A::$W{<:Any,<:SparseTriangular}, b::AbstractVecOrMat)
            return ldiv!(A, _promote_rhs(A.parent, b))
        end
    end
end

# The determinant of a triangular matrix is the product of its diagonal (a
# missing diagonal entry is a zero), as `LinearAlgebra.det` of a triangular
# matrix; `logdet` is `log(det)` (a negative real determinant throws a
# `DomainError`, as for LU).
det(F::SparseTriangular) = prod(_diag_of(F.data); init=one(eltype(F)))
logabsdet(F::SparseTriangular) = _logabsdet_diag(_diag_of(F.data), 1)
function logdet(F::SparseTriangular)
    l, s = logabsdet(F)
    return l + log(s)
end
"""
    factor_nnz(F) -> Int

The number of stored nonzeros in a factorization `F` (e.g. the sum of its
factors).
"""
factor_nnz(F::SparseTriangular) = nnz(F.data)

# In-place dense factorizations do not apply to the native sparse matrix types
# (the sparse factors change sparsity structure). Dispatch them here so the
# dense `AbstractMatrix` methods are never selected for a sparse operand.
for f in (:cholesky!, :ldlt!, :bunchkaufman!, :lu!, :qr!, :lq!)
    name = String(f)
    out = name[1:(end - 1)]
    msg = "in-place `$(name)` is not supported for Jabr.SparseMatrixCSC; use the out-of-place `$(out)(A)` factorization"
    @eval function $f(A::SparseMatrixCSC; kwargs...)
        return throw(ArgumentError($msg))
    end
end

# --- factorization dispatch --------------------------------------------------

# Keyword arguments are forwarded to the selected factorization (`ldlt`, `lu`
# or `qr`); triangular/diagonal inputs take no factorization options, so
# keywords for them throw rather than being silently ignored.
function factorize(A::SparseMatrixCSC; kwargs...)
    m, n = size(A)
    _check_entries(A)
    if m == n
        if _pattern_istril(A) || _pattern_istriu(A)
            isempty(kwargs) || throw(
                ArgumentError(
                    "factorize: keyword arguments are not supported for a triangular or diagonal sparse matrix",
                ),
            )
            # A diagonal matrix is a `SparseTriangular` too: a factorization
            # type with the full factor API (`det`, `F'`, `ldiv!`, `issuccess`,
            # ...), which the internal `Diagonal` helper lacks.
            return SparseTriangular(_csc_form(A), _pattern_istriu(A))
        end
        # Hermitian: always a pivoted (Bunch–Kaufman) LDLᵀ, since the
        # unpivoted `ldlt(:auto)` backends are not backward stable on general
        # indefinite matrices. With an explicit `parallel = true` select the
        # threaded pivoted backend (the simplicial one would throw). The LU
        # default `method = :auto` accepts any `parallel` value.
        if ishermitian(A)
            forced = _parallel_forced(get(kwargs, :parallel, :auto))
            bk = forced ? :bunch_kaufman_supernodal : :bunch_kaufman
            return ldlt(A; merge((method=bk,), kwargs)...)
        end
        return lu(A; kwargs...)
    end
    return qr(A; kwargs...)
end

# A sparse symmetric/Hermitian view selects as its (O(nnz)) materialized
# matrix: Bunch–Kaufman `ldlt` when Hermitian, else (complex symmetric) `lu`.
function factorize(
    A::Union{SymmetricView{<:Any,<:SparseMatrixCSC},HermitianView{<:Any,<:SparseMatrixCSC}};
    kwargs...,
)
    return factorize(_full_sparse(A); kwargs...)
end

# --- `\` and `ldiv!` on the raw matrix types ---------------------------------

function Base.:\(A::SparseMatrixCSC, b::AbstractVecOrMat)
    m, n = size(A)
    if m == n
        if _pattern_istril(A)
            if _pattern_istriu(A)
                return Diagonal(_sparse_diagonal(A)) \ b # COV_EXCL_LINE
            end
            return _lower(A, b)
        end
        if _pattern_istriu(A)
            return _upper(A, b)
        end
        return factorize(A) \ b # COV_EXCL_LINE
    end
    return qr(A) \ b # COV_EXCL_LINE
end

function ldiv!(A::SparseMatrixCSC, b::AbstractVector)
    m, n = size(A)
    if m == n
        if _pattern_istril(A)
            # `b` is indexed under `@inbounds`; a singular `A` throws before
            # `b` is modified.
            _check_rhs_rows(n, b)
            if _pattern_istriu(A)
                d = _sparse_diagonal(A)
                k = findfirst(iszero, d)
                k === nothing || throw(SingularException(k))
                @inbounds for j in 1:n
                    b[j] /= d[j]
                end
                return b
            end
            C = _csc_form(A)
            _check_tri_nonsingular(C, true)
            return _solve_lower!(C, b)
        end
        if _pattern_istriu(A)
            _check_rhs_rows(n, b)
            C = _csc_form(A)
            _check_tri_nonsingular(C, false)
            return _solve_upper!(C, b)
        end
        return ldiv!(factorize(A), b)
    end
    return ldiv!(qr(A), b)
end

# Matrix RHS: without this method the generic dense `ldiv!(::AbstractMatrix, B)`
# would densify `A` (an O(n³) solve ignoring its sparse structure).
function ldiv!(A::SparseMatrixCSC, B::AbstractMatrix)
    m, n = size(A)
    if m == n
        if _pattern_istril(A) || _pattern_istriu(A)
            _pattern_istril(A) &&
                _pattern_istriu(A) &&
                return ldiv!(Diagonal(_sparse_diagonal(A)), B)
            _check_rhs_rows(n, B)
            C = _csc_form(A)
            lower = _pattern_istril(C)
            _check_tri_nonsingular(C, lower)
            for c in axes(B, 2)
                lower ? _solve_lower!(C, view(B, :, c)) : _solve_upper!(C, view(B, :, c))
            end
            return B
        end
        return ldiv!(factorize(A), B)
    end
    return ldiv!(qr(A), B)
end

# Triangular matrix RHS helpers (solve each column).
_lower(A::SparseMatrixCSC, b::AbstractVector) = _solve_lower!(A, _promote_rhs(A, b))
_upper(A::SparseMatrixCSC, b::AbstractVector) = _solve_upper!(A, _promote_rhs(A, b))
function _lower(A::SparseMatrixCSC, B::AbstractMatrix)
    A = _csc_form(A)
    X = _promote_rhs(A, B)
    for c in axes(B, 2)
        _solve_lower!(A, view(X, :, c))
    end
    return X
end
function _upper(A::SparseMatrixCSC, B::AbstractMatrix)
    A = _csc_form(A)
    X = _promote_rhs(A, B)
    for c in axes(B, 2)
        _solve_upper!(A, view(X, :, c))
    end
    return X
end
