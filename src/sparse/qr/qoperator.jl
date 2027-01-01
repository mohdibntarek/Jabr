# Implicit `Q` operator for the sparse QR factorization.
#
# `Q = H_1 H_2 … H_n` (economy/full Householder product) is represented by the
# Householder vectors `V` and scalars `tau`; `V` lives in the `iprow`-permuted
# row space (identity for the simplicial/supernodal backends, non-trivial for
# the multifrontal backend). `Q` is orthogonal/unitary, so `Q' == Q⁻¹`.

struct SparseQRQ{T}
    V::SparseMatrixCSC{T}
    tau::Vector{T}
    iprow::Vector{Int}
    m::Int
    n::Int
end

struct SparseAdjointQRQ{T,Q<:SparseQRQ{T}}
    Q::Q
end
Base.parent(A::SparseAdjointQRQ) = A.Q
Base.adjoint(Q::SparseQRQ) = SparseAdjointQRQ(Q)
Base.adjoint(A::SparseAdjointQRQ) = A.Q

Base.size(Q::SparseQRQ) = (Q.m, Q.m)
Base.size(Q::SparseQRQ, d::Integer) = d == 1 || d == 2 ? Q.m : 1
Base.size(A::SparseAdjointQRQ) = size(A.Q)
Base.size(A::SparseAdjointQRQ, d::Integer) = size(A.Q, d)
Base.eltype(::Type{<:SparseQRQ{T}}) where {T} = T
Base.eltype(::Type{<:SparseAdjointQRQ{T}}) where {T} = T

# Apply H_k (rev=false) or H_n…H_1 (rev=true) to a single V-space vector.
function _apply_reflectors!(Q::SparseQRQ, y::AbstractVector, rev::Bool)
    Q.V.dense && return _apply_reflectors_dense!(Q, y, rev)
    rng = rev ? (Q.n:-1:1) : (1:Q.n)
    V = Q.V
    Vp = V.colptr
    Vi = V.rowval
    Vx = V.nzval
    @inbounds for k in rng
        p0 = Vp[k]
        p1 = Vp[k + 1] - 1
        τ = rev ? Q.tau[k] : conj(Q.tau[k])
        s = zero(eltype(y))
        for p in p0:p1
            s += conj(Vx[p]) * y[Vi[p]]
        end
        s *= τ
        for p in p0:p1
            y[Vi[p]] -= Vx[p] * s
        end
    end
    return y
end

# Apply H_k to column c of Y (the per-column kernel, kept type-stable so the
# parallel loop below compiles cleanly).
@inline function _happly_col!(
    Y::AbstractMatrix,
    Vp::Vector{Int},
    Vi::Vector{Int},
    Vx::AbstractVector,
    k::Int,
    τ,
    c::Int,
)
    p0 = Vp[k]
    p1 = Vp[k + 1] - 1
    s = zero(eltype(Y))
    @inbounds for p in p0:p1
        s += conj(Vx[p]) * Y[Vi[p], c]
    end
    s *= τ
    @inbounds for p in p0:p1
        Y[Vi[p], c] -= Vx[p] * s
    end
    return Y
end

# Apply H_k (rev=false) or H_n…H_1 (rev=true) to every column of Y. Each
# reflector is loaded once and applied to all columns (better cache reuse than
# looping columns first), and the independent columns are spread across threads
# when there are enough of them to amortize the launch (thin-RHS applies stay
# serial).
function _apply_reflectors!(Q::SparseQRQ, Y::AbstractMatrix, rev::Bool)
    Q.V.dense && return _apply_reflectors_dense!(Q, Y, rev)
    rng = rev ? (Q.n:-1:1) : (1:Q.n)
    V = Q.V
    Vp = V.colptr
    Vi = V.rowval
    Vx = V.nzval
    enabled = _resolve_parallel(:auto) && size(Y, 2) >= 4
    @inbounds for k in rng
        τ = rev ? Q.tau[k] : conj(Q.tau[k])
        _parfor(axes(Y, 2), enabled) do c
            _happly_col!(Y, Vp, Vi, Vx, k, τ, c)
        end
    end
    return Y
end

# Dense-backed V: unpack once and apply H_k via BLAS-1/2 (dot + axpy) over the
# reflector tail. `rev == false` applies H_1…H_n (Qᴴ); `rev == true` H_n…H_1 (Q).
function _apply_reflectors_dense!(Q::SparseQRQ, y::AbstractVector, rev::Bool)
    rng = rev ? (Q.n:-1:1) : (1:Q.n)
    if Q.V.dense && Q.V.triangular === :lower
        m = Q.m
        Vz = Q.V.nzval
        @inbounds for k in rng
            s = zero(eltype(y))
            for i in k:m
                vi = i == k ? one(eltype(Vz)) : Vz[_dense_lower_pos(m, i, k)]
                s += conj(vi) * y[i]
            end
            s *= rev ? Q.tau[k] : conj(Q.tau[k])
            for i in k:m
                vi = i == k ? one(eltype(Vz)) : Vz[_dense_lower_pos(m, i, k)]
                y[i] -= s * vi
            end
        end
        return y
    end
    Vmat = Matrix(Q.V)                        # m×n (unit-lower)
    @inbounds for k in rng
        v = view(Vmat, k:Q.m, k)
        yk = view(y, k:Q.m)
        s = (rev ? Q.tau[k] : conj(Q.tau[k])) * _sdot(v, yk)
        yk .-= s .* v
    end
    return y
end

function _apply_reflectors_dense!(Q::SparseQRQ, Y::AbstractMatrix, rev::Bool)
    rng = rev ? (Q.n:-1:1) : (1:Q.n)
    if Q.V.dense && Q.V.triangular === :lower
        m = Q.m
        Vz = Q.V.nzval
        @inbounds for k in rng
            τ = rev ? Q.tau[k] : conj(Q.tau[k])
            for c in axes(Y, 2)
                s = zero(eltype(Y))
                for i in k:m
                    vi = i == k ? one(eltype(Vz)) : Vz[_dense_lower_pos(m, i, k)]
                    s += conj(vi) * Y[i, c]
                end
                s *= τ
                for i in k:m
                    vi = i == k ? one(eltype(Vz)) : Vz[_dense_lower_pos(m, i, k)]
                    Y[i, c] -= s * vi
                end
            end
        end
        return Y
    end
    Vmat = Matrix(Q.V)
    @inbounds for k in rng
        v = view(Vmat, k:Q.m, k)
        τ = rev ? Q.tau[k] : conj(Q.tau[k])
        for c in axes(Y, 2)
            yc = view(Y, k:Q.m, c)
            s = τ * _sdot(v, yc)
            yc .-= s .* v
        end
    end
    return Y
end

# B ← Q B (rev = true) or B ← Qᴴ B (rev = false). With a row-permuted V-space
# the Householder product `Q_perm` acts in the permuted row coordinates and the
# factorization reconstructs `A[:,q] = P⁻¹ Q_perm R`; the public operator is the
# orthogonal matrix `Q = P⁻¹ Q_perm`, so `Q * R = A[:,q]` and
# `Q' * b = Q_perm' * P * b` (matching `_qr_solve!`, which gathers `b[iprow]`).
function _qmul!(Q::SparseQRQ, B::AbstractVecOrMat, rev::Bool)
    # The reflector kernels index `B` under `@inbounds`: reject a wrongly sized
    # operand before touching it.
    size(B, 1) == Q.m || throw(
        DimensionMismatch(
            "Q is $(Q.m)×$(Q.m) but the operand has $(size(B, 1)) rows (expected $(Q.m))",
        ),
    )
    ident = true
    @inbounds for k in eachindex(Q.iprow)
        if Q.iprow[k] != k
            ident = false
            break
        end
    end
    if ident
        # Identity row permutation: apply the reflectors directly in place.
        return _apply_reflectors!(Q, B, rev)
    end
    ip = invperm(Q.iprow)
    if rev
        # Q B = P⁻¹ (Q_perm B)
        if B isa AbstractVector
            Y = copy(B)
            _apply_reflectors!(Q, Y, true)
            B .= Y[ip]
        else
            Y = copy(B)
            _apply_reflectors!(Q, Y, true)
            B .= Y[ip, :]
        end
    else
        # Qᴴ B = Q_permᴴ (P B)
        if B isa AbstractVector
            Y = B[Q.iprow]
            _apply_reflectors!(Q, Y, false)
            B .= Y
        else
            Y = B[Q.iprow, :]
            _apply_reflectors!(Q, Y, false)
            B .= Y
        end
    end
    return B
end

lmul!(Q::SparseQRQ, B::AbstractVecOrMat) = _qmul!(Q, B, true)
lmul!(adjQ::SparseAdjointQRQ, B::AbstractVecOrMat) = _qmul!(adjQ.Q, B, false)

# Right multiplication: B ← B * Q or B ← B * Qᴴ, via the identity
# B * Q = (Qᴴ Bᴴ)ᴴ (Q orthogonal, so Qᴴ == Q⁻¹). A vector `B` is an `m×1`
# matrix (as in `LinearAlgebra`), so `B * Q` is only defined for a 1×1 `Q`.
function _check_rmul_vector(B::AbstractVector, Q)
    size(Q, 1) == 1 || throw(
        DimensionMismatch(
            "a length-$(length(B)) vector is a $(length(B))×1 matrix and cannot " *
            "multiply a $(size(Q, 1))×$(size(Q, 1)) Q from the left; use " *
            "`Q' * v` or `transpose(v) * Q` / `v' * Q` for a row vector",
        ),
    )
    return nothing
end
function _check_rmul_matrix(B::AbstractMatrix, Q)
    size(B, 2) == size(Q, 1) || throw(
        DimensionMismatch(
            "B has $(size(B, 2)) columns but Q is $(size(Q, 1))×$(size(Q, 1))"
        ),
    )
    return nothing
end

function rmul!(B::AbstractVector, Q::SparseQRQ)
    _check_rmul_vector(B, Q)
    tmp = conj.(B)
    _qmul!(Q, tmp, false)
    @inbounds for i in eachindex(B)
        B[i] = conj(tmp[i])
    end
    return B
end

function rmul!(B::AbstractMatrix, Q::SparseQRQ)
    _check_rmul_matrix(B, Q)
    X = _adjoint_dense(B)
    _qmul!(Q, X, false)
    _copy_adjoint!(B, X)
    return B
end

function rmul!(B::AbstractVector, adjQ::SparseAdjointQRQ)
    _check_rmul_vector(B, adjQ)
    tmp = conj.(B)
    _qmul!(adjQ.Q, tmp, true)
    @inbounds for i in eachindex(B)
        B[i] = conj(tmp[i])
    end
    return B
end

function rmul!(B::AbstractMatrix, adjQ::SparseAdjointQRQ)
    _check_rmul_matrix(B, adjQ)
    X = _adjoint_dense(B)
    _qmul!(adjQ.Q, X, true)
    _copy_adjoint!(B, X)
    return B
end

# Dense adjoint helpers (avoid relying on LinearAlgebra wrapper methods).
function _adjoint_dense(B::AbstractMatrix)
    T = eltype(B)
    X = Matrix{T}(undef, size(B, 2), size(B, 1))
    @inbounds for j in 1:size(B, 2), i in 1:size(B, 1)
        X[j, i] = conj(B[i, j])
    end
    return X
end
function _copy_adjoint!(B::AbstractMatrix, X::AbstractMatrix)
    @inbounds for j in 1:size(B, 2), i in 1:size(B, 1)
        B[i, j] = conj(X[j, i])
    end
    return B
end

# --- QrFactor accessors ------------------------------------------------------

# Stdlib-style properties (as `LinearAlgebra.QRPivoted` / SparseArrays'
# `QRSparse`): `F.Q` (implicit unitary operator), `F.R`, `F.p` = `F.pcol` (the
# column permutation, also the Jabr field `F.q`) and `F.prow` (the row
# permutation; the public `Q` already absorbs the internal row ordering, so it
# is the identity and `F.Q * F.R ≈ A[F.prow, F.pcol]`).
function Base.getproperty(F::QrFactor, s::Symbol)
    s === :Q && return SparseQRQ(
        getfield(F, :V),
        getfield(F, :tau),
        getfield(F, :iprow),
        getfield(F, :m),
        getfield(F, :n),
    )
    (s === :p || s === :pcol) && return getfield(F, :q)
    s === :prow && return collect(1:getfield(F, :m))
    return getfield(F, s)
end
function Base.propertynames(::QrFactor, private::Bool=false)
    return (
        :Q,
        :R,
        :p,
        :pcol,
        :prow,
        :q,
        :m,
        :n,
        :rtol,
        :full,
        :rank_revealing,
        (private ? (:V, :tau, :iq, :iprow) : ())...,
    )
end

# `Jabr.q(F)` is the column permutation for every factor kind (as `F.q`).
q(F::QrFactor) = getfield(F, :q)
r(F::QrFactor) = F.R

# Materializing and allocating products for the implicit Q operator.
function Base.Matrix(Q::SparseQRQ)
    M = Matrix{eltype(Q.tau)}(undef, Q.m, Q.m)
    fill!(M, zero(eltype(M)))
    for i in 1:Q.m
        M[i, i] = one(eltype(M))
    end
    return _qmul!(Q, M, true)
end
function Base.Matrix(A::SparseAdjointQRQ)
    # `_adjoint_dense` (not `adjoint`, which needs LinearAlgebra and returns a
    # lazy wrapper) materializes Qᴴ as a plain `Matrix`.
    return _adjoint_dense(Matrix(A.Q))
end
# The allocating products return the element type of the product (as
# `LinearAlgebra`'s `Q * B`), e.g. a complex result for a complex `Q` times a
# real `B`; the in-place `lmul!`/`rmul!` keep `B`'s type and throw if the
# result does not fit.
function _qprod_copy(Q, B::AbstractArray)
    return copyto!(similar(B, promote_type(eltype(Q), eltype(B))), B)
end
function Base.:*(Q::SparseQRQ, B::AbstractVecOrMat)
    return lmul!(Q, _qprod_copy(Q, B))
end
function Base.:*(A::SparseAdjointQRQ, B::AbstractVecOrMat)
    return lmul!(A, _qprod_copy(A, B))
end
function Base.:*(B::AbstractVector, Q::SparseQRQ)
    return rmul!(_qprod_copy(Q, B), Q)
end
function Base.:*(B::AbstractMatrix, Q::SparseQRQ)
    return rmul!(_qprod_copy(Q, B), Q)
end
function Base.:*(B::AbstractVector, A::SparseAdjointQRQ)
    return rmul!(_qprod_copy(A, B), A)
end
function Base.:*(B::AbstractMatrix, A::SparseAdjointQRQ)
    return rmul!(_qprod_copy(A, B), A)
end
