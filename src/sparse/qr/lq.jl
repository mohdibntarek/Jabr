# LQ factorization A = L Q of a wide (m ≤ n) matrix, with `L` m×m lower
# triangular and `Q` m×n with orthonormal rows. Computed by QR of the adjoint:
#
#     A' = Q_R R_R   ⇒   A = R_R' Q_R' = L Q
#
# so `L = R_R'` (the adjoint of the QR `R`) and `Q = Q_R'` (the adjoint of the
# QR `Q`, restricted to its first `m` rows).

# `LqFactor` is a `Factorization` so that the generic `adjoint` gives the lazy
# `AdjointFactorization` wrapper used by the adjoint solve below.
#
# The factor is of `C = A[:, q]` with `C = L * Q_lq`; `q` is the 1-based column
# permutation of `A` (`q[new] = old`, length `n`), and `iq = invperm(q)`. All
# solves and `Matrix(F)` map back to `A`'s original column order, so a caller
# never has to know about `q` except for introspection via `Jabr.perm(F)`.
struct LqFactor{T} <: AbstractFactorization{T}
    L::SparseMatrixCSC{T}
    Q::SparseQRQ{T}   # the QR Q operator of C' (full n×n); the LQ Q is Q'[1:m, :]
    m::Int
    n::Int
    q::Vector{Int}    # column permutation of A: factor is of C = A[:, q]
    iq::Vector{Int}
end

# Backward-compatible constructor for the natural ordering (q = identity).
function LqFactor(L::SparseMatrixCSC{T}, Q::SparseQRQ{T}, m::Int, n::Int) where {T}
    return LqFactor(L, Q, m, n, collect(1:n), collect(1:n))
end

# Build the sparse-backed lower triangular L = adjoint(R) directly from the
# dense-backed upper triangular packed R of the QR of Aᵀ, skipping the
# dense-transpose + generic SparseMatrixCSC construction (which scans/sorts
# every entry). Exact zeros are dropped like `SparseMatrixCSC(Matrix(...))`.
function _dense_lq_lower_from_qr(R::SparseMatrixCSC{T}) where {T}
    m = size(R, 1)
    Rnz = R.nzval
    colptr = Vector{Int}(undef, m + 1)
    colptr[1] = 1
    maxnnz = m * (m + 1) ÷ 2
    rowval = Vector{Int}(undef, maxnnz)
    Lnz = Vector{T}(undef, maxnnz)
    k = 0
    @inbounds for j in 1:m
        for i in j:m
            v = conj(Rnz[(i - 1) * i ÷ 2 + j])
            if !iszero(v)
                k += 1
                rowval[k] = i
                Lnz[k] = v
            end
        end
        colptr[j + 1] = k + 1
    end
    resize!(rowval, k)
    resize!(Lnz, k)
    return SparseMatrixCSC{T}(m, m, colptr, rowval, Lnz, Val(:trusted_sorted))
end

"""
    lq(A; method = :auto, ordering = :natural, perm = nothing)

Sparse LQ factorization `A = L * Q` of a wide `m×n` matrix (`m ≤ n`), with `L`
`m×m` lower-triangular and `Q` `m×n` with orthonormal rows. As for
`LinearAlgebra.lq`, `F.L` is the triangular factor and `F.Q` the orthogonal
factor: an implicit `n×n` unitary operator whose first `m` rows are `Q`, so
`F.L * Matrix(F.Q)[1:m, :] ≈ A[:, F.p]`. `F.p` (alias `F.pcol`, `F.q`) is the
column permutation.

`lq` takes no `rtol`: its solves assume full row rank (a nonsingular `L`). For
a rank-deficient wide system use `qr(A; rtol)`, whose `WideQrFactor` returns
the minimum-norm least-squares solution.

# Custom column ordering
The factor is computed for `C = A[:, q]` and `C = L * Q_lq`; solves and
`Matrix(F)` map back to `A`'s original column order. `perm = p` is an explicit
1-based Julia column permutation of length `n` with `p[new] = old`
(column `p[new]` of `A` becomes column `new` of `C`); `Jabr.perm(F) == p`.
`ordering = p` is an alias, and `ordering = :user` / `:custom` / `:perm`
requires `perm`. Automatic `ordering = :natural` (default), `:colamd` (treated
as `:natural` for wide LQ) and `:auto` use the natural column order. Invalid
permutations throw `ArgumentError`.
"""
function lq(
    A::Union{
        SparseMatrixCSC,
        SymmetricView{<:Any,<:SparseMatrixCSC},
        HermitianView{<:Any,<:SparseMatrixCSC},
    };
    method::Symbol=:auto,
    ordering=:natural,
    perm=nothing,
)
    m, n = size(A)
    _check_entries(A)
    m <= n || throw(
        DimensionMismatch("LQ requires a matrix with at most as many rows as columns")
    )
    _validate_ordering(
        ordering,
        perm,
        n,
        (:natural, :colamd, :auto),
        "unknown LQ column ordering :$ordering; use :natural, :colamd, :auto, or pass `perm`",
    )
    dense_input = !(A isa SparseMatrixCSC) || A.dense
    if method == :dense || (method == :auto && dense_input)
        q = if perm !== nothing || ordering isa AbstractVector
            _normalized_perm_vec(ordering, perm, n)
        else
            collect(1:n)
        end
        @static if _DENSE_BACKEND_ZIG_COMPILED
            if _effective_dense_backend(eltype(A)) === :zig
                Fz = _zig_dense_lq(A, q, 0.0, false, :auto)
                Fz === nothing || return Fz
            end
        end
        B = _dense_qr_transpose_copy(A, q)
        Fqr = _dense_qr_factor!(B, collect(1:m); rtol=0.0, full=false, blas=:auto)
        L = _dense_lq_lower_from_qr(Fqr.R)
        return LqFactor(L, Fqr.Q, m, n, q, invperm(q))
    end
    S = A isa SparseMatrixCSC ? A : SparseMatrixCSC(A)
    eff = (ordering isa Symbol && ordering in (:colamd, :auto)) ? :natural : ordering
    q = _resolve_qr_perm(S, n, eff, perm)
    C = _permute_columns(S, q)
    mt = (method == :auto && dense_input) ? :dense : method
    Fqr = qr(adjoint(C); method=mt, ordering=:natural)
    L = adjoint(Fqr.R)   # m×m lower triangular
    return LqFactor(L, Fqr.Q, m, n, q, invperm(q))
end

# Stdlib-style properties: `F.Q` is the LQ orthogonal factor (the adjoint of
# the stored QR operator of `C'`), `F.p`/`F.pcol` the column permutation.
function Base.getproperty(F::LqFactor, s::Symbol)
    s === :Q && return adjoint(getfield(F, :Q))
    (s === :p || s === :pcol) && return getfield(F, :q)
    return getfield(F, s)
end
function Base.propertynames(::LqFactor, private::Bool=false)
    return (:L, :Q, :p, :pcol, :q, :m, :n, (private ? (:iq,) : ())...)
end

Base.size(F::LqFactor) = (F.m, F.n)
Base.size(F::LqFactor, d::Integer) =
    if d == 1
        F.m
    elseif d == 2
        F.n
    else
        1
    end
Base.eltype(::Type{<:LqFactor{T}}) where {T} = T
factor_nnz(F::LqFactor) = nnz(F.L)
perm(F::LqFactor) = F.q
colperm(F::LqFactor) = F.q

function Base.Matrix(F::LqFactor)
    # C = A[:, q] = L * Qthinᴴ = (Qthin * Lᴴ)ᴴ; build the thin Q action directly
    # on an n×m workspace instead of materializing the full n×n Q, then
    # un-permute columns back to A (A[:, q] = C  ⇒  A = C[:, iq]).
    T = eltype(F)
    X = Matrix{T}(undef, F.n, F.m)
    fill!(X, zero(T))
    Lh = Matrix(adjoint(F.L))
    copyto!(view(X, 1:F.m, :), Lh)
    lmul!(getfield(F, :Q), X)
    C = Matrix{T}(undef, F.m, F.n)
    @inbounds for j in 1:F.n, i in 1:F.m
        C[i, j] = conj(X[j, i])
    end
    ident = true
    @inbounds for k in 1:F.n
        if F.iq[k] != k
            ident = false
            break
        end
    end
    ident && return C
    return C[:, F.iq]
end

# --- solves ------------------------------------------------------------------
#
# A = L Q with L m×m lower triangular and Q m×n with orthonormal rows
# (Q Qᴴ = I_m), so A is full row rank (m ≤ n):
#
#   A \ b  = Qᴴ (L \ b)   (minimum-norm solution)
#   Aᴴ \ b = Lᴴ \ (Q b)   (least-squares solution of Aᴴ x = b)
#
# `Qᴴ z` embeds the m-vector z into Q's n-space ([z; 0]) and applies the n×n QR
# Q operator `F.Q` of Aᵀ; `Q b` applies `adjoint(F.Q)` to b (length n) and keeps
# the first m entries.

@inline function _lq_forward_solve!(L, x)
    if L isa SparseMatrixCSC && !L.dense
        _solve_lower!(L, x)
    else
        ldiv!(lower(L), x)
    end
    return x
end

@inline function _lq_adjoint_solve!(L, y)
    if L isa SparseMatrixCSC && !L.dense
        _solve_tri_adj!(L, y, false, true)
    else
        ldiv!(adjoint(lower(L)), y)
    end
    return y
end

function _rect_solve(F::LqFactor, b::AbstractVector; parallel=:auto)
    _resolve_serial(parallel, "the sparse solve")
    Base.require_one_based_indexing(b)
    length(b) == F.m || throw(
        DimensionMismatch(
            "RHS length $(length(b)) does not match the $(F.m) rows of the LQ factor"
        ),
    )
    x = zeros(promote_type(eltype(F), eltype(b)), F.n)
    copyto!(x, b)
    _lq_forward_solve!(F.L, view(x, 1:F.m))
    lmul!(getfield(F, :Q), x)
    # x currently solves C z = b with C = A[:, q]; un-permute to A x = b:
    # A[q] = C  ⇒  x_A[q] = z  (i.e. x_A = z[iq]).
    ident = true
    @inbounds for k in 1:F.n
        if F.iq[k] != k
            ident = false
            break
        end
    end
    ident && return x
    out = similar(x)
    @inbounds for k in 1:F.n
        out[k] = x[F.iq[k]]
    end
    return out
end

function _rect_solve(F::LqFactor, B::AbstractMatrix; parallel=:auto)
    _resolve_serial(parallel, "the sparse solve")
    Base.require_one_based_indexing(B)
    size(B, 1) == F.m ||
        throw(DimensionMismatch("RHS has $(size(B, 1)) rows; expected $(F.m)"))
    T = promote_type(eltype(F), eltype(B))
    X = zeros(T, F.n, size(B, 2))::Matrix{T}
    copyto!(view(X, 1:F.m, :), B)
    if F.L isa SparseMatrixCSC && !F.L.dense
        for c in axes(X, 2)
            _solve_lower!(F.L, view(X, 1:F.m, c))
        end
    else
        ldiv!(lower(F.L), view(X, 1:F.m, :))
    end
    lmul!(getfield(F, :Q), X)
    ident = true
    @inbounds for k in 1:F.n
        if F.iq[k] != k
            ident = false
            break
        end
    end
    ident && return X
    out = Matrix{T}(undef, F.n, size(B, 2))
    @inbounds for c in axes(X, 2), k in 1:F.n
        out[k, c] = X[F.iq[k], c]
    end
    return out
end

function Base.:\(F::LqFactor, b::AbstractVecOrMat; parallel=:auto)
    return _rect_solve(F, _promote_rhs(F, b); parallel=parallel)
end

# `F'` returns a lazy adjoint factor wrapper. `Aᴴ` is n×m full column rank,
# so its solve returns the least-squares solution of min ‖Aᴴ x - b‖.
# (`SparseAdjointFactor` is defined in `common/types.jl`.)
Base.adjoint(F::LqFactor) = SparseAdjointFactor(F)
function _rect_solve(
    A::SparseAdjointFactor{<:Any,<:LqFactor}, b::AbstractVector; parallel=:auto
)
    _resolve_serial(parallel, "the sparse solve")
    F = A.parent
    Base.require_one_based_indexing(b)
    length(b) == F.n || throw(
        DimensionMismatch(
            "RHS length $(length(b)) does not match the $(F.n) columns of the LQ factor"
        ),
    )
    w = copy(b)
    @inbounds for k in 1:F.n
        if F.iq[k] != k
            w = w[F.q]
            break
        end
    end
    lmul!(adjoint(getfield(F, :Q)), w)
    y = w[1:F.m]
    return _lq_adjoint_solve!(F.L, y)
end
function _rect_solve(
    A::SparseAdjointFactor{<:Any,<:LqFactor}, B::AbstractMatrix; parallel=:auto
)
    _resolve_serial(parallel, "the sparse solve")
    F = A.parent
    Base.require_one_based_indexing(B)
    size(B, 1) == F.n ||
        throw(DimensionMismatch("RHS has $(size(B, 1)) rows; expected $(F.n)"))
    W = copy(B)
    @inbounds for k in 1:F.n
        if F.iq[k] != k
            W = W[F.q, :]
            break
        end
    end
    lmul!(adjoint(getfield(F, :Q)), W)
    Y = W[1:F.m, :]
    if F.L isa SparseMatrixCSC && !F.L.dense
        for c in axes(Y, 2)
            _solve_tri_adj!(F.L, view(Y, :, c), false, true)
        end
    else
        ldiv!(adjoint(lower(F.L)), Y)
    end
    return Y
end
function Base.:\(
    A::SparseAdjointFactor{<:Any,<:LqFactor}, b::AbstractVecOrMat; parallel=:auto
)
    return _rect_solve(A, _promote_rhs(A.parent, b); parallel=parallel)
end

# `transpose(F)` solves `Aᵀ x = b`: the adjoint solve for a real factor, and
# `x = conj(Aᴴ \ conj(b))` for a complex one.
Base.transpose(F::LqFactor{<:Real}) = SparseAdjointFactor(F)
Base.transpose(F::LqFactor) = SparseTransposeFactor(F)
function _rect_solve(
    A::SparseTransposeFactor{<:Any,<:LqFactor}, B::AbstractVecOrMat; parallel=:auto
)
    X = _rect_solve(SparseAdjointFactor(A.parent), conj(B); parallel=parallel)
    return conj!(X)
end
function Base.:\(
    A::SparseTransposeFactor{<:Any,<:LqFactor}, b::AbstractVecOrMat; parallel=:auto
)
    return _rect_solve(A, _promote_rhs(A.parent, b); parallel=parallel)
end

# `solve!(x, F', b)` / `solve!(x, transpose(F), b)`: `b` has `n` rows and the
# least-squares solution `x` has `m`.
function solve!(
    x::AbstractVecOrMat,
    A::_SparseAdjOrTrans{<:Any,<:LqFactor},
    b::AbstractVecOrMat;
    parallel=:auto,
)
    (x isa AbstractVector) == (b isa AbstractVector) || throw(
        DimensionMismatch(
            "the output and the right-hand side must both be vectors or both matrices"
        ),
    )
    F = A.parent
    size(x, 1) == F.m ||
        throw(DimensionMismatch("output has $(size(x, 1)) rows; expected $(F.m)"))
    size(x, 2) == size(b, 2) ||
        throw(DimensionMismatch("output has $(size(x, 2)) columns; expected $(size(b, 2))"))
    copyto!(x, _rect_solve(A, _promote_rhs(F, b); parallel=parallel))
    return x
end
