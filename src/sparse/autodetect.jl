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

# Backward substitution U x = b (U upper-triangular, non-unit diagonal).
function _solve_upper!(U::SparseMatrixCSC, b::AbstractVector)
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

# Solve Lᴴ x = b for a sparse lower-triangular L in O(nnz).
function _solve_lower_adj!(L::SparseMatrixCSC, b::AbstractVector)
    n = L.n
    Lp = L.colptr
    Li = L.rowval
    Lx = L.nzval
    @inbounds for j in n:-1:1
        q = Lp[j]
        (q <= Lp[j + 1] - 1 && Li[q] == j && !iszero(Lx[q])) || throw(SingularException(j))
        s = zero(eltype(b))
        for p in (q + 1):(Lp[j + 1] - 1)
            s += conj(Lx[p]) * b[Li[p]]
        end
        b[j] = (b[j] - s) / conj(Lx[q])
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

function ldiv!(F::SparseTriangular, b::AbstractVector)
    F.upper ? _solve_upper!(F.data, b) : _solve_lower!(F.data, b)
    return b
end

function ldiv!(F::SparseTriangular, B::AbstractMatrix)
    for c in axes(B, 2) # COV_EXCL_LINE
        ldiv!(F, view(B, :, c)) # COV_EXCL_LINE
    end # COV_EXCL_LINE
    return B # COV_EXCL_LINE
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
    if m == n
        if istril(A) || istriu(A)
            isempty(kwargs) || throw(
                ArgumentError(
                    "factorize: keyword arguments are not supported for a triangular or diagonal sparse matrix",
                ),
            )
            istril(A) && istriu(A) && return Diagonal(_sparse_diagonal(A))
            return SparseTriangular(A, istriu(A))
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
        if istril(A)
            if istriu(A)
                return Diagonal(_sparse_diagonal(A)) \ b # COV_EXCL_LINE
            end
            return _lower(A, b)
        end
        if istriu(A)
            return _upper(A, b)
        end
        return factorize(A) \ b # COV_EXCL_LINE
    end
    return qr(A) \ b # COV_EXCL_LINE
end

function ldiv!(A::SparseMatrixCSC, b::AbstractVector)
    m, n = size(A)
    if m == n
        if istril(A)
            if istriu(A)
                d = _sparse_diagonal(A)
                @inbounds for j in 1:n
                    iszero(d[j]) && throw(SingularException(j))
                    b[j] /= d[j]
                end
                return b
            end
            return _solve_lower!(A, b)
        end
        if istriu(A)
            return _solve_upper!(A, b)
        end
        return ldiv!(factorize(A), b)
    end
    return ldiv!(qr(A), b)
end

# Triangular matrix RHS helpers (solve each column).
_lower(A::SparseMatrixCSC, b::AbstractVector) = _solve_lower!(A, _promote_rhs(A, b))
_upper(A::SparseMatrixCSC, b::AbstractVector) = _solve_upper!(A, _promote_rhs(A, b))
function _lower(A::SparseMatrixCSC, B::AbstractMatrix)
    X = _promote_rhs(A, B)
    for c in axes(B, 2)
        _solve_lower!(A, view(X, :, c))
    end
    return X
end
function _upper(A::SparseMatrixCSC, B::AbstractMatrix)
    X = _promote_rhs(A, B)
    for c in axes(B, 2)
        _solve_upper!(A, view(X, :, c))
    end
    return X
end
