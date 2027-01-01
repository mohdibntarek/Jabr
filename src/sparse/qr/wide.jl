# Wide-matrix QR (`m < n`), completing the native `qr` contract.
#
# A square/tall Householder QR does not exist for a wide operand (there is no
# sub-diagonal to annihilate in the first `m` columns in the tall sense). The
# complete factorization is the transposed one:
#
#     Aᴴ = Q R,   Q (n×m) with orthonormal columns, R (m×m) upper triangular,
#
# i.e. the LQ factorization `A = L Q_lq` of the wide operand (`L = Rᴴ` is `m×m`
# lower triangular and `Q_lq = Qᴴ` is `m×n` with orthonormal rows). This mirrors
# the Zig JABR `qr_core.qrWide` (`lq` + `lqSolve`).
#
# The minimum-norm least-squares solution of `A x = b` follows from
# `A = L Q_lq`: `z = L \ b`, `x = Q_lqᴴ z = Q z` (with `Q` the thin QR factor of
# `Aᴴ`), which is the Moore–Penrose solution `A⁺ b`. Rank-deficient columns are
# zeroed with the same `rtol` threshold as the tall factor.
#
# We store the materialized `A[:,q]` (the fill-reducing column permutation `q`
# is applied to `A`'s columns, matching the tall `qr` convention) as the QR
# factor of its conjugate transpose; `A` itself is recovered by un-permuting.
struct WideQrFactor{T} <: AbstractFactorization{T}
    F::QrFactor{T}   # QR of (A[:,q])ᴴ, dimensions (n, m)
    q::Vector{Int}   # column permutation of A: the factor is of C = A[:,q]
    iq::Vector{Int}
    m::Int           # rows of A
    n::Int           # columns of A
end

Base.size(F::WideQrFactor) = (F.m, F.n)
Base.size(F::WideQrFactor, d::Integer) =
    if d == 1
        F.m
    elseif d == 2
        F.n
    else
        1
    end
Base.eltype(::Type{<:WideQrFactor{T}}) where {T} = T

# Field accessors mirroring `QrFactor`: `F.Q` is the (full) Q operator of `Aᴴ`,
# `F.R` its upper-triangular factor, `F.L` the LQ lower factor (= `F.Rᴴ`), and
# `F.rtol` the rank-revealing tolerance. `F.q`/`F.iq` remain the A-column
# permutation (identical to the tall factor's `q`/`iq`).
function Base.getproperty(F::WideQrFactor, s::Symbol)
    s === :Q && return getfield(F, :F).Q
    s === :R && return getfield(F, :F).R
    s === :L && return adjoint(getfield(F, :F).R)
    s === :V && return getfield(F, :F).V
    s === :tau && return getfield(F, :F).tau
    s === :rtol && return getfield(F, :F).rtol
    s === :full && return getfield(F, :F).full
    (s === :p || s === :pcol) && return getfield(F, :q)
    s === :prow && return collect(1:getfield(F, :m))
    return getfield(F, s)
end

function Base.propertynames(::WideQrFactor, private::Bool=false)
    return (
        :Q,
        :R,
        :L,
        :p,
        :pcol,
        :prow,
        :q,
        :m,
        :n,
        :rtol,
        :full,
        (private ? (:F, :V, :tau, :iq) : ())...,
    )
end

q(F::WideQrFactor) = getfield(F, :q)
r(F::WideQrFactor) = F.R
perm(F::WideQrFactor) = F.q
colperm(F::WideQrFactor) = F.q
factor_nnz(F::WideQrFactor) = factor_nnz(F.F)

# Rank of a wide matrix equals the rank of its `m×m` R (the diagonal scan is
# exact for `rtol = 0`; a positive `rtol` is a threshold on `max|diag(R)|`).
rank(F::WideQrFactor) = rank(F.F)

function _dense_wide_qr(
    A::AbstractMatrix{T};
    method::Symbol=:dense,
    ordering=:colamd,
    perm=nothing,
    rtol::Real=0.0,
    full::Bool=false,
    blas=:auto,
) where {T}
    m, n = size(A)
    m < n || throw(DimensionMismatch("wide_qr requires m < n"))
    _validate_ordering(
        ordering,
        perm,
        n,
        (:colamd, :natural, :auto),
        "unknown QR column ordering :$ordering; use :colamd, :natural, :auto, or pass `perm`",
    )
    q = if perm !== nothing || ordering isa AbstractVector
        _normalized_perm_vec(ordering, perm, n)
    else
        collect(1:n)
    end
    B = _dense_qr_transpose_copy(A, q)
    F = _dense_qr_factor!(B, collect(1:m); rtol=rtol, full=full, blas=blas)
    return WideQrFactor(F, q, invperm(q), m, n)
end

"""
    wide_qr(A; method = :auto, ordering = :colamd, perm = nothing, rtol = 0.0, full = false)

Factor a wide `m×n` matrix (`m < n`) through the QR of its transpose, returning a
[`WideQrFactor`](@ref). `A[:,q] = L * Q_lq` with `L` `m×m` lower-triangular and
`Q_lq` `m×n` with orthonormal rows; equivalently `(A[:,q])ᵀ = Q * R` with `Q`
`n×m` orthonormal and `R` `m×m` upper-triangular. `F \\ b` is the minimum-norm
least-squares solution. The keywords mirror the tall `qr` where they apply:
`method`/`ordering`/`perm`/`rtol`/`full`.

An explicit `perm = p` (1-based `p[new] = old`, length `n` = columns of `A`) or
`ordering = p` is applied to `A`'s columns before factorizing `(A[:, p])ᵀ`;
`Jabr.perm(F) == F.q == p` exactly and `F \\ b` solves the original system in
the original variable order. `ordering = :user` / `:custom` / `:perm` requires
`perm`; `:colamd` is treated as `:natural` unless `perm` is given. Invalid
permutations throw `ArgumentError`.
"""
function wide_qr(
    A::SparseMatrixCSC{T};
    method::Symbol=:auto,
    ordering=:colamd,
    perm=nothing,
    rtol::Real=0.0,
    full::Bool=false,
    blas=:auto,
    parallel=:none,
) where {T}
    m, n = size(A)
    m < n || throw(DimensionMismatch("wide_qr requires m < n"))
    A.dense && return _dense_wide_qr(
        Matrix(A);
        method=method,
        ordering=ordering,
        perm=perm,
        rtol=rtol,
        full=full,
        blas=blas,
    )
    _validate_ordering(
        ordering,
        perm,
        n,
        (:colamd, :natural, :auto),
        "unknown QR column ordering :$ordering; use :colamd, :natural, :auto, or pass `perm`",
    )
    # A column reordering of `A` is a row reordering of `Aᵀ`, which leaves the
    # thin R of the QR of `Aᵀ` (the LQ `L`) unchanged in structure, so the
    # fill-reducing `:colamd` has nothing to reduce and is treated as `:natural`
    # unless an explicit permutation is supplied.
    # (The tall COLAMD helper also assumes `m ≥ n` and rejects wide patterns.)
    eff = (ordering isa Symbol && ordering in (:colamd, :auto)) ? :natural : ordering
    q = _resolve_qr_perm(A, n, eff, perm)
    C = _permute_columns(A, q)
    # QR of the tall transpose Cᵀ (n×m) with natural column order; the user
    # ordering has already been applied to A's columns above. The `QrFactor`
    # assertion narrows the public `qr` return (which also admits `WideQrFactor`)
    # for the type-stable constructor below.
    Fraw = qr(
        adjoint(C);
        method=method,
        ordering=:natural,
        rtol=rtol,
        full=full,
        blas=blas,
        parallel=parallel,
    )
    Fraw isa QrFactor ||
        throw(ArgumentError("wide_qr internal error: expected a tall QR factor"))
    return WideQrFactor(Fraw, q, invperm(q), m, n)
end

# --- solves ------------------------------------------------------------------
#
# A = L Q_lq, L = Rᴴ (m×m lower), Q_lq = Qᴴ (m×n, orthonormal rows). The
# minimum-norm least-squares solution of `A x = b` is
#
#     z = L \ b   (forward substitution with Rᴴ)
#     x = Q_lqᴴ z = Q z   (thin Q of Aᴴ)
#
# A numerically deficient diagonal (|R[j,j]| ≤ rtol·max|diag(R)|) makes the
# forward substitution non-minimum-norm, so the `m×m` `L` pseudoinverse is used
# in that case (see `_wide_lsolve!`).

# z = L \ b in place: L = Rᴴ, R upper triangular, thresholded forward
# substitution. When a deficient pivot is found the plain substitution is not
# the minimum-norm solution (the deficiency need not be trailing in the natural
# order), so the Moore–Penrose pseudoinverse of the `m×m` `L` is used instead.
function _wide_lsolve!(F::WideQrFactor, b::AbstractVector)
    m = F.m
    R = F.F.R
    τ = _qr_rthresh(F.F, F.F.rtol)
    if R.dense && R.triangular === :upper && R.n == m
        Rz = R.nzval
        deficient = false
        @inbounds for j in 1:m
            if abs(Rz[_dense_upper_pos(j, j)]) <= τ
                deficient = true
                break
            end
        end
        if deficient
            L = Matrix(adjoint(R))[1:m, 1:m]
            b .= _dense_pinv(L; rtol=_pinv_rtol(F.F.rtol, eltype(L), m)) * b
            return b
        end
        @inbounds for j in 1:m
            s = zero(eltype(b))
            for i in 1:(j - 1)
                s += conj(Rz[_dense_upper_pos(i, j)]) * b[i]
            end
            b[j] = (b[j] - s) / conj(Rz[_dense_upper_pos(j, j)])
        end
        return b
    end
    Rp = R.colptr
    Ri = R.rowval
    Rx = R.nzval
    deficient = false
    @inbounds for j in 1:m
        d = zero(eltype(b))
        for p in Rp[j]:(Rp[j + 1] - 1)
            if Ri[p] == j
                d = Rx[p]
                break
            end
        end
        if abs(d) <= τ
            deficient = true
            break
        end
    end
    if deficient
        L = Matrix(adjoint(R))[1:m, 1:m]
        b .= _dense_pinv(L; rtol=_pinv_rtol(F.F.rtol, eltype(L), m)) * b
        return b
    end
    @inbounds for j in 1:m
        d = zero(eltype(b))
        s = zero(eltype(b))
        for p in Rp[j]:(Rp[j + 1] - 1)
            i = Ri[p]
            if i == j
                d = Rx[p]
            elseif i < j
                s += conj(Rx[p]) * b[i]
            end
        end
        b[j] = (b[j] - s) / conj(d)
    end
    return b
end

function _rect_solve(F::WideQrFactor, b::AbstractVector; parallel=:auto)
    _resolve_serial(parallel, "the sparse solve")
    Base.require_one_based_indexing(b)
    length(b) == F.m || throw(
        DimensionMismatch(
            "RHS length $(length(b)) does not match the $(F.m) rows of the wide QR factor",
        ),
    )
    T = promote_type(eltype(F), eltype(b))
    z = Vector{T}(undef, F.m)
    copyto!(z, b)
    _wide_lsolve!(F, z)
    x = zeros(T, F.n)
    copyto!(view(x, 1:F.m), z)
    lmul!(F.Q, x)                    # x = Q * [z; 0]
    # scatter the permuted columns back to A's column order
    sol = Vector{T}(undef, F.n)
    @inbounds for k in 1:F.n
        sol[F.q[k]] = x[k]
    end
    return sol
end

function _rect_solve(F::WideQrFactor, B::AbstractMatrix; parallel=:auto)
    _resolve_serial(parallel, "the sparse solve")
    Base.require_one_based_indexing(B)
    size(B, 1) == F.m ||
        throw(DimensionMismatch("RHS has $(size(B, 1)) rows; expected $(F.m)"))
    T = promote_type(eltype(F), eltype(B))
    X = Matrix{T}(undef, F.n, size(B, 2))
    for c in axes(B, 2)
        X[:, c] = _rect_solve(F, B[:, c])
    end
    return X
end

function Base.:\(F::WideQrFactor, b::AbstractVecOrMat; parallel=:auto)
    return _rect_solve(F, _promote_rhs(F, b); parallel=parallel)
end

# Reconstruction `A` from the stored factors (un-permuting the columns):
# C = A[:,q] = (Q_full[:,1:m] * R[1:m,:])ᵀ.
function _reconstruct(F::WideQrFactor)
    n = F.n
    m = F.m
    T = eltype(F.F)
    # Build Cᵀ = Q_full * [R; 0] in an n×m workspace (no full n×n Q).
    X = Matrix{T}(undef, n, m)
    fill!(X, zero(T))
    R = F.F.R
    if R.dense && R.triangular === :upper && R.n == m
        Rz = R.nzval
        @inbounds for j in 1:m, i in 1:j
            X[i, j] = Rz[_dense_upper_pos(i, j)]
        end
    else
        Rmat = Matrix(R)
        for j in 1:m, i in 1:m
            X[i, j] = Rmat[i, j]
        end
    end
    lmul!(F.F.Q, X)                      # X = Cᵀ = (A[:,q])ᵀ
    out = Matrix{T}(undef, m, n)
    @inbounds for j in 1:n
        jj = F.iq[j]
        for i in 1:m
            out[i, j] = conj(X[jj, i])
        end
    end
    return out
end

Base.Matrix(F::WideQrFactor) = _reconstruct(F)

# The wide factor's numerical rank is the rank of the stored tall QR factor
# (`LinearAlgebra.rank(F::WideQrFactor)` is defined above).

# In-place solves of the rectangular factors (as the dense `ldiv!`): the
# solution overwrites `B` when it fits (`Aᴴ` of an LQ factor is tall), and a
# wide system's minimum-norm solution, longer than `B`, throws.
for FT in (:WideQrFactor, :LqFactor, :(_SparseAdjOrTrans{<:Any,<:LqFactor}))
    @eval function ldiv!(F::$FT, B::AbstractVecOrMat; parallel=:auto)
        return _ldiv_into!(B, _rect_solve(F, B; parallel=parallel))
    end
end
