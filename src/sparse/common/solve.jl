# Shared solve routines and the public solve interface.

# Packed dense-triangle index helpers (shared by dense-backed factor solves).
@inline _dense_lower_pos(m::Int, i::Int, j::Int) =
    ((j - 1) * (2m - j + 2)) ÷ 2 + (i - j) + 1
@inline _dense_upper_pos(i::Int, j::Int) = ((j - 1) * j) ÷ 2 + i

# ---------------------------------------------------------------------------
# Supernodal triangular solves
# ---------------------------------------------------------------------------

function _solve_supernodal!(
    F::AbstractSupernodal{TF}, xp::AbstractVector{TX}, enabled::Bool
) where {TF,TX}
    firstcol = _firstcol(F)
    lastcol = _lastcol(F)
    extrows = _extrows(F)

    # The diagonal/off-diagonal blocks are stored flat (column-major), so the
    # triangular solves and scatter/gather are done directly on the flat buffers
    # with explicit indices — no per-supernode `reshape(view(...))`/`LowerTriangular`
    # wrappers, so a solve allocates nothing.

    # Forward solve: L y = xp (scatter form). A supernode's parent always owns a
    # strictly larger column range (parent index > child index), so supernode
    # index order *is* a topological order and no assembly-tree metadata needs
    # to be rebuilt. O(nnz(L)) work, no allocations. (Left serial: the scatter
    # writes ancestor rows, so two same-level supernodes would race.)
    _fwd_supernodal!(F, xp, firstcol, lastcol, extrows)

    # Backward solve: L' x = y (gather form; ancestors before descendants).
    # Serial: level-scheduling the backward solve was measured ~1.9× *slower*
    # than the serial gather at 8 threads (the level buckets are small, so the
    # per-level task spawn dominates; and the single-RHS solve is on the hot
    # path of every factorization use). The `enabled` flag only affects the
    # multi-RHS column loop (`ldiv!(F, B)`) below. See the threading benchmark in
    # the commit history.
    _bwd_supernodal!(F, xp, firstcol, lastcol, extrows)

    return xp
end

function _fwd_supernodal!(
    F::AbstractSupernodal{TF},
    xp::AbstractVector{TX},
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    extrows::PackedRows{Vector{Int}},
) where {TF,TX}
    diag = getfield(F, :diag)::Vector{TF}
    offdiag = getfield(F, :offdiag)::Vector{TF}
    diagptr = _diagptr(F)
    offptr = _offptr(F)
    edata = extrows.data::Vector{Int}
    eptr = extrows.ptr
    ns = length(firstcol)

    @inbounds for j in 1:ns
        f = firstcol[j]
        w = lastcol[j] - f + 1
        do_ = diagptr[j]
        # dense forward solve Ld·y = xp[f:f+w-1] (lower triangular, column-major)
        for k in 1:w
            xp[f + k - 1] /= diag[do_ + (k - 1) * w + (k - 1)]
            xk = xp[f + k - 1]
            for i in (k + 1):w
                xp[f + i - 1] -= diag[do_ + (k - 1) * w + (i - 1)] * xk
            end
        end
        # scatter Loff·y onto ancestor rows
        m = eptr[j + 1] - eptr[j]
        m == 0 && continue
        oo = offptr[j]
        e0 = eptr[j]
        for k in 1:w
            xk = xp[f + k - 1]
            base = oo + (k - 1) * m
            for t in 1:m
                xp[edata[e0 + t - 1]] -= offdiag[base + t - 1] * xk
            end
        end
    end
    return xp
end

function _bwd_supernodal!(
    F::AbstractSupernodal{TF},
    xp::AbstractVector{TX},
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    extrows::PackedRows{Vector{Int}},
) where {TF,TX}
    ns = length(firstcol)
    @inbounds for j in ns:-1:1
        _bwd_supernode!(F, xp, firstcol, lastcol, extrows, j)
    end
    return xp
end

# One supernode of the backward (L' x = y) gather solve.
function _bwd_supernode!(
    F::AbstractSupernodal{TF},
    xp::AbstractVector{TX},
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    extrows::PackedRows{Vector{Int}},
    j::Int,
) where {TF,TX}
    T = TX
    diag = getfield(F, :diag)::Vector{TF}
    offdiag = getfield(F, :offdiag)::Vector{TF}
    diagptr = _diagptr(F)
    offptr = _offptr(F)
    edata = extrows.data::Vector{Int}
    eptr = extrows.ptr

    f = firstcol[j]
    w = lastcol[j] - f + 1
    m = eptr[j + 1] - eptr[j]
    if m != 0
        oo = offptr[j]
        e0 = eptr[j]
        for k in 1:w
            s = zero(T)
            base = oo + (k - 1) * m
            @simd for t in 1:m
                s += conj(offdiag[base + t - 1]) * xp[edata[e0 + t - 1]]
            end
            xp[f + k - 1] -= s
        end
    end
    do_ = diagptr[j]
    # dense backward solve Ldᴴ·x = xp[f:f+w-1]
    for k in w:-1:1
        s = zero(T)
        for i in (k + 1):w
            s += conj(diag[do_ + (k - 1) * w + (i - 1)]) * xp[f + i - 1]
        end
        xp[f + k - 1] = (xp[f + k - 1] - s) / conj(diag[do_ + (k - 1) * w + (k - 1)])
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Simplicial triangular solves
# ---------------------------------------------------------------------------

function _solve_simplicial!(L::SparseMatrixCSC, bp::AbstractVector)
    if L.dense
        n = size(L, 1)
        if L.triangular === :lower && L.m == n
            # Direct packed-lower triangular solves (no n×n unpack allocation).
            nz = L.nzval
            T = eltype(bp)
            @inbounds for j in 1:n
                pos = _dense_lower_pos(n, j, j)
                dj = nz[pos]
                iszero(dj) && throw(SingularException(j))
                bp[j] /= dj
                yj = bp[j]
                for i in (j + 1):n
                    bp[i] -= nz[_dense_lower_pos(n, i, j)] * yj
                end
            end
            @inbounds for j in n:-1:1
                s = zero(T)
                for i in (j + 1):n
                    s += conj(nz[_dense_lower_pos(n, i, j)]) * bp[i]
                end
                dj = nz[_dense_lower_pos(n, j, j)]
                bp[j] = (bp[j] - s) / conj(dj)
            end
            return bp
        end
        # Fallback for nontriangular dense factors.
        M = Matrix(L)
        ldiv!(lower(M), bp)
        ldiv!(adjoint(lower(M)), bp)
        return bp
    end
    n = size(L, 1)
    Lp = L.colptr
    Li = L.rowval
    Lx = L.nzval

    @inbounds for j in 1:n
        dj = Lx[Lp[j]]
        bp[j] /= dj
        yj = bp[j]
        for p in (Lp[j] + 1):(Lp[j + 1] - 1)
            bp[Li[p]] -= Lx[p] * yj
        end
    end

    @inbounds for j in n:-1:1
        dj = Lx[Lp[j]]
        s = zero(eltype(bp))
        @simd for p in (Lp[j] + 1):(Lp[j + 1] - 1)
            s += conj(Lx[p]) * bp[Li[p]]
        end
        bp[j] = (bp[j] - s) / dj
    end

    return bp
end

# ---------------------------------------------------------------------------
# Public solve interface
# ---------------------------------------------------------------------------

function ldiv!(F::SimplicialFactor, b::AbstractVector; parallel=:auto)
    p = F.p
    bp = b[p]
    _solve_simplicial!(F.L, bp)
    @inbounds for k in 1:length(p)
        b[p[k]] = bp[k]
    end
    return b
end

function ldiv!(
    F::AbstractSupernodal{TF}, b::AbstractVector{TB}; parallel=:auto
) where {TF,TB}
    p = _p(F)
    bp = b[p]
    _solve_supernodal!(F, bp, _resolve_parallel(parallel))
    @inbounds for k in 1:length(p)
        b[p[k]] = bp[k]
    end
    return b
end

function ldiv!(F::AbstractNativeLinearAlgebra, B::AbstractMatrix; parallel=:auto)
    enabled = _resolve_parallel(parallel)
    _parfor(1:size(B, 2), enabled) do c
        return _ldiv_col!(F, view(B, :, c), enabled)
    end
    return B
end

_ldiv_col!(F::SimplicialFactor, b, enabled) = ldiv!(F, b)

function _ldiv_col!(F::AbstractSupernodal, b, enabled)
    p = _p(F)
    bp = b[p]
    _solve_supernodal!(F, bp, enabled)
    @inbounds for k in 1:length(p)
        b[p[k]] = bp[k]
    end
    return b
end

# Convert the RHS to a promoted element type (factor eltype ⨯ RHS eltype) so a
# factor and RHS of differing types still solve. This makes e.g. a Dual-valued
# factor work with a Float64 RHS (ForwardDiff differentiation w.r.t. the matrix),
# mirroring LinearAlgebra's `\(::Factorization, B)` promotion. The broadcast
# materializes a *concrete* array (a Matrix/Vector, or a sparse array for sparse
# RHS), so the subsequent `ldiv!` dispatches statically.
function _promote_rhs(F, b)
    T2 = promote_type(eltype(F), eltype(b))
    return T2.(b)
end

function Base.:\(F::AbstractNativeLinearAlgebra, b::AbstractVecOrMat; parallel=:auto)
    x = _promote_rhs(F, b)
    ldiv!(F, x; parallel=parallel)
    return x
end

# ---------------------------------------------------------------------------
# Factorization inspection
# ---------------------------------------------------------------------------

function Base.Matrix(F::SimplicialFactor)
    return Matrix(F.L)
end

function Base.Matrix(F::AbstractSupernodal)
    n = size(F, 1)
    T = eltype(F)
    L = fill!(Matrix{T}(undef, n, n), zero(T))
    firstcol = _firstcol(F)
    lastcol = _lastcol(F)
    extrows = _extrows(F)
    @inbounds for j in eachindex(firstcol)
        f = firstcol[j]
        l = lastcol[j]
        w = l - f + 1
        Dd = _diag_block(F, j)
        for jj in f:l, ii in jj:l
            L[ii, jj] = Dd[ii - f + 1, jj - f + 1]
        end
        Doff = _offdiag_block(F, j)
        for (idx, r) in enumerate(extrows[j])
            for jj in f:l
                L[r, jj] = Doff[idx, jj - f + 1]
            end
        end
    end
    return L
end

Base.size(F::AbstractSupernodal) = (getfield(F, :n), getfield(F, :n))
Base.size(F::AbstractSupernodal, d::Integer) = d == 1 || d == 2 ? getfield(F, :n) : 1
Base.size(F::SimplicialFactor) = size(F.L)
Base.size(F::SimplicialFactor, d::Integer) = size(F.L, d)

function factor_nnz(F::SimplicialFactor)
    return nnz(F.L)
end

function factor_nnz(F::AbstractSupernodal)
    s = 0
    ptr = _diagptr(F)
    optr = _offptr(F)
    for j in 1:(length(ptr) - 1)
        w = _lastcol(F)[j] - _firstcol(F)[j] + 1
        s += w * (w + 1) ÷ 2                 # lower triangle of diagonal block
        s += optr[j + 1] - optr[j]           # off-diagonal block entries
    end
    return s
end

# ---------------------------------------------------------------------------
# LU solves
# ---------------------------------------------------------------------------

function ldiv!(F::LuFactor, b::AbstractVector; parallel=:auto)
    n = size(F.L, 1)
    R = F.R
    C = F.C
    # row scaling: b̃ = R·b
    @inbounds for i in 1:n
        b[i] *= R[i]
    end
    bp = b[F.p]
    if F.L.dense
        n = size(F.L, 1)
        if F.L.triangular === :lower &&
            F.U.triangular === :upper &&
            F.L.m == n &&
            F.U.m == n
            Lz = F.L.nzval
            Uz = F.U.nzval
            @inbounds for j in 1:n
                yj = bp[j]
                for i in (j + 1):n
                    bp[i] -= Lz[_dense_lower_pos(n, i, j)] * yj
                end
            end
            @inbounds for j in n:-1:1
                diag = Uz[_dense_upper_pos(j, j)]
                iszero(diag) && throw(SingularException(j))
                bp[j] /= diag
                xj = bp[j]
                for i in 1:(j - 1)
                    bp[i] -= Uz[_dense_upper_pos(i, j)] * xj
                end
            end
        else
            # dense-backed triangular factors: unpack and use BLAS triangular solves
            ML = Matrix(F.L)
            MU = Matrix(F.U)
            ldiv!(lower(ML), bp)
            ldiv!(upper(MU), bp)
        end
    else
        Lp = F.L.colptr
        Li = F.L.rowval
        Lx = F.L.nzval
        Up = F.U.colptr
        Ui = F.U.rowval
        Ux = F.U.nzval

        # forward: L y = bp (unit diagonal stored as the first entry of each column)
        @inbounds for j in 1:n
            yj = bp[j]
            for q in (Lp[j] + 1):(Lp[j + 1] - 1)
                bp[Li[q]] -= Lx[q] * yj
            end
        end
        # backward: U x = bp (diagonal is the last entry of each column)
        @inbounds for j in n:-1:1
            qlast = Up[j + 1] - 1
            bp[j] /= Ux[qlast]
            xj = bp[j]
            for q in Up[j]:(qlast - 1)
                bp[Ui[q]] -= Ux[q] * xj
            end
        end
    end

    # un-permute the column ordering: x is indexed by the permuted columns, so
    # b[q[k]] = bp[k] (scatter form, no temporary).
    @inbounds for k in 1:n
        b[F.q[k]] = bp[k]
    end
    # column scaling: x = C·y
    @inbounds for i in 1:n
        b[i] *= C[i]
    end
    return b
end

function ldiv!(F::LuFactor, B::AbstractMatrix; parallel=:auto)
    enabled = _resolve_parallel(parallel)
    _parfor(1:size(B, 2), enabled) do c
        return ldiv!(F, view(B, :, c))
    end
    return B
end

function Base.:\(F::LuFactor, b::AbstractVecOrMat; parallel=:auto)
    return ldiv!(F, _promote_rhs(F, b); parallel=parallel)
end

perm(F::LuFactor) = F.p
q(F::LuFactor) = F.q
colperm(F::LuFactor) = F.q
Base.size(F::LuFactor) = size(F.L)
Base.size(F::LuFactor, d::Integer) = size(F.L, d)

factor_nnz(F::LuFactor) = nnz(F.L) + nnz(F.U)

# ---------------------------------------------------------------------------
# QR (least-squares) solves
# ---------------------------------------------------------------------------

# Moore–Penrose pseudoinverse of a square dense matrix `R` (the thin triangular
# factor of a rank-deficient QR/LQ solve), computed with the direct
# rank-revealing QR + LQ factorizations only (no SVD pseudoinverse).
# With `R[:,q] = Q * Rp` and rank `r`, the top `r` rows `M = Rp[1:r, :]` have
# full row rank; `lq(M) \ I` is `M⁺`, so `R⁺ = scatter(M⁺ * Q_rᴴ)` gives the
# minimum-norm least-squares solution for any column permutation.
function _dense_pinv(R::AbstractMatrix; rtol::Real)
    isnan(rtol) && throw(ArgumentError("rtol must not be NaN"))
    n = size(R, 1)
    size(R, 2) == n || throw(DimensionMismatch("_dense_pinv requires a square matrix"))
    n == 0 && return zeros(eltype(R), 0, 0)
    T = eltype(R)
    S = R isa SparseMatrixCSC ? R : SparseMatrixCSC(R)
    F = rank_revealing_qr(S; rtol=rtol)
    r = rank(F)
    r == 0 && return zeros(T, n, n)
    Qfull = Matrix(F.Q)
    Qr = view(Qfull, :, 1:r)
    Rp = Matrix(F.R)
    M = Matrix{T}(Rp[1:r, :])
    Lf = lq(M; method=:dense)
    Mplus = Lf \ _ident_matrix(T, r, r)
    P = Mplus * adjoint(Qr)
    Pout = similar(P)
    @inbounds for k in 1:n
        Pout[F.q[k], :] .= view(P, k, :)
    end
    return Pout
end

# x = least-squares solution of min ‖C x - b‖, C = A[:,q] = Q R (with the rows
# of the Householder vectors possibly permuted by iprow).
function _qr_solve!(F::QrFactor, y::AbstractVector, x::AbstractVector)
    F.R.dense && return _qr_solve_dense!(F, y, x)
    n = F.n
    R = F.R
    Rp = R.colptr
    Ri = R.rowval
    Rx = R.nzval

    # y = Qᴴ b (apply Householder reflections in order), in V's row space
    @inbounds for k in 1:n
        _happly!(F.V.colptr, F.V.rowval, F.V.nzval, k, conj(F.tau[k]), y)
    end

    # z = R \ y[1:n] (column-oriented back substitution). The diagonal R[j,j] is
    # read by an explicit search so a rank-deficient (|diag| ≤ rtol·max|diag|)
    # diagonal — which the sparse R storage drops as an exact zero — is handled
    # as `z[j] = 0` (least-squares), instead of dividing by a wrong entry.
    τ = _qr_rthresh(F, F.rtol)
    if F.rank_revealing || F.rtol > 0
        deficient = false
        @inbounds for j in 1:n
            d = zero(eltype(y))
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
            Rmat = Matrix(F.R)[1:n, 1:n]
            z = _dense_pinv(Rmat; rtol=F.rtol) * y[1:n]
            @inbounds for k in 1:n
                x[F.q[k]] = z[k]
            end
            return x
        end
    end
    @inbounds for j in n:-1:1
        d = zero(eltype(y))
        for p in Rp[j]:(Rp[j + 1] - 1)
            if Ri[p] == j
                d = Rx[p]
                break
            end
        end
        if abs(d) <= τ
            y[j] = zero(eltype(y))
        else
            y[j] /= d
        end
        yj = y[j]
        for p in Rp[j]:(Rp[j + 1] - 1)
            i = Ri[p]
            i == j && continue
            y[i] -= Rx[p] * yj
        end
    end

    # x[q[k]] = z[k]
    @inbounds for k in 1:n
        x[F.q[k]] = y[k]
    end
    return x
end

# Dense-backed QR solve: unpack V and R once, apply the Householder reflections
# (Qᴴ = H_1 H_2 … H_n in order) via BLAS-1/2, then rank-aware back-substitution.
function _qr_solve_dense!(F::QrFactor, y::AbstractVector, x::AbstractVector)
    n = F.n
    m = F.m
    if F.V.dense && F.V.triangular === :lower && F.R.dense && F.R.triangular === :upper
        Vz = F.V.nzval
        Rz = F.R.nzval
        tau = F.tau
        @inbounds for k in 1:n
            s = zero(eltype(y))
            for i in k:m
                vi = i == k ? one(eltype(Vz)) : Vz[_dense_lower_pos(m, i, k)]
                s += conj(vi) * y[i]
            end
            s *= conj(tau[k])
            for i in k:m
                vi = i == k ? one(eltype(Vz)) : Vz[_dense_lower_pos(m, i, k)]
                y[i] -= s * vi
            end
        end
        τ = _qr_rthresh(F, F.rtol)
        if F.rank_revealing || F.rtol > 0
            deficient = false
            @inbounds for j in 1:n
                if abs(Rz[_dense_upper_pos(j, j)]) <= τ
                    deficient = true
                    break
                end
            end
            if deficient
                Rmat = Matrix(F.R)[1:n, 1:n]
                z = _dense_pinv(Rmat; rtol=F.rtol) * y[1:n]
                @inbounds for k in 1:n
                    x[F.q[k]] = z[k]
                end
                return x
            end
        end
        @inbounds for j in n:-1:1
            d = Rz[_dense_upper_pos(j, j)]
            if abs(d) <= τ
                y[j] = zero(eltype(y))
            else
                y[j] /= d
            end
            yj = y[j]
            if !iszero(yj)
                for i in 1:(j - 1)
                    y[i] -= Rz[_dense_upper_pos(i, j)] * yj
                end
            end
        end
        @inbounds for k in 1:n
            x[F.q[k]] = y[k]
        end
        return x
    end
    Vmat = Matrix(F.V)                 # m×n (lower, unit diagonal)
    Rmat = Matrix(F.R)                 # n×n (or m×n) upper
    tau = F.tau
    @inbounds for k in 1:n
        v = view(Vmat, k:m, k)
        yk = view(y, k:m)
        s = conj(tau[k]) * dot(v, yk)
        yk .-= s .* v
    end
    τ = _qr_rthresh(F, F.rtol)
    @inbounds for j in n:-1:1
        d = Rmat[j, j]
        if abs(d) <= τ
            y[j] = zero(eltype(y))
        else
            y[j] /= d
        end
        yj = y[j]
        if !iszero(yj)
            @views y[1:(j - 1)] .-= Rmat[1:(j - 1), j] .* yj
        end
    end
    @inbounds for k in 1:n
        x[F.q[k]] = y[k]
    end
    return x
end

# Rank-revealing threshold: `rtol` times the largest |diagonal| of R. `rtol == 0`
# makes rank detection exact (only structural/zero diagonals are deficient).
function _qr_rthresh(F::QrFactor, rtol::Real)
    rtol <= 0 && return zero(real(eltype(F.R)))
    dmax = zero(real(eltype(F.R)))
    if F.R.dense
        @inbounds for j in 1:F.n
            a = abs(_getindex(F.R, j, j))
            a > dmax && (dmax = a)
        end
        return rtol * dmax
    end
    Rp = F.R.colptr
    Ri = F.R.rowval
    Rx = F.R.nzval
    @inbounds for j in 1:F.n
        for p in Rp[j]:(Rp[j + 1] - 1)
            if Ri[p] == j
                a = abs(Rx[p])
                a > dmax && (dmax = a)
                break
            end
        end
    end
    return rtol * dmax
end

function ldiv!(F::QrFactor, b::AbstractVector; parallel=:auto)
    length(b) == F.m || throw(
        DimensionMismatch(
            "RHS length $(length(b)) does not match the $(F.m) rows of the QR factor"
        ),
    )
    y = b[F.iprow]
    x = fill!(Vector{eltype(b)}(undef, F.n), zero(eltype(b)))
    return _qr_solve!(F, y, x)
end

function ldiv!(F::QrFactor, B::AbstractMatrix; parallel=:auto)
    size(B, 1) == F.m ||
        throw(DimensionMismatch("RHS has $(size(B,1)) rows; expected $(F.m)"))
    X = zeros(promote_type(eltype(F), eltype(B)), F.n, size(B, 2))
    enabled = _resolve_parallel(parallel)
    _parfor(1:size(B, 2), enabled) do c
        # Single indexed copy: `B[inds, c]` on a Matrix is a Vector that already
        # applies the iprow row permutation (one allocation per column).
        y = B[F.iprow, c]
        return _qr_solve!(F, y, view(X, :, c))
    end
    return X
end

function Base.:\(F::QrFactor, b::AbstractVector; parallel=:auto)
    return ldiv!(F, _promote_rhs(F, b); parallel=parallel)
end
function Base.:\(F::QrFactor, B::AbstractMatrix; parallel=:auto)
    return ldiv!(F, _promote_rhs(F, B); parallel=parallel)
end

perm(F::QrFactor) = F.q
colperm(F::QrFactor) = F.q
Base.size(F::QrFactor) = (F.m, F.n)
Base.size(F::QrFactor, d::Integer) =
    if d == 1
        F.m
    elseif d == 2
        F.n
    else
        1
    end
factor_nnz(F::QrFactor) = nnz(F.V) + nnz(F.R)

# Dense reconstruction of the upper-triangular factor R.
Base.Matrix(F::QrFactor) = Matrix(F.R)

# ---------------------------------------------------------------------------
# LDLᵀ solves
# ---------------------------------------------------------------------------

function _solve_supernodal_ldl!(F::LdltFactor, xp::AbstractVector, enabled::Bool)
    T = eltype(xp)
    firstcol = F.firstcol
    lastcol = F.lastcol
    extrows = F.extrows
    ns = length(firstcol)

    # Flat-buffer block access (column-major); no per-supernode wrappers, so the
    # solve allocates nothing.
    diag = F.diag
    offdiag = F.offdiag
    diagptr = F.diagptr
    offptr = F.offptr
    edata = extrows.data::Vector{Int}
    eptr = extrows.ptr

    # Forward: L y = xp (L unit lower; scatter form, supernode index order is
    # topological). O(nnz(L)), no assembly-tree rebuild.
    @inbounds for j in 1:ns
        f = firstcol[j]
        w = lastcol[j] - f + 1
        do_ = diagptr[j]
        # unit-lower forward solve (no division by diagonal)
        for k in 1:w
            xk = xp[f + k - 1]
            for i in (k + 1):w
                xp[f + i - 1] -= diag[do_ + (k - 1) * w + (i - 1)] * xk
            end
        end
        m = eptr[j + 1] - eptr[j]
        m == 0 && continue
        oo = offptr[j]
        e0 = eptr[j]
        for k in 1:w
            xk = xp[f + k - 1]
            base = oo + (k - 1) * m
            for t in 1:m
                xp[edata[e0 + t - 1]] -= offdiag[base + t - 1] * xk
            end
        end
    end

    # Diagonal: z = D⁻¹ y (D is stored on the diagonal of each block).
    @inbounds for j in 1:ns
        f = firstcol[j]
        w = lastcol[j] - f + 1
        do_ = diagptr[j]
        for k in 1:w
            xp[f + k - 1] /= diag[do_ + (k - 1) * w + (k - 1)]
        end
    end

    # Backward: Lᴴ x = z (Lᴴ unit upper; gather form, ancestors first).
    @inbounds for j in ns:-1:1
        f = firstcol[j]
        w = lastcol[j] - f + 1
        m = eptr[j + 1] - eptr[j]
        if m != 0
            oo = offptr[j]
            e0 = eptr[j]
            for k in 1:w
                s = zero(T)
                base = oo + (k - 1) * m
                @simd for t in 1:m
                    s += conj(offdiag[base + t - 1]) * xp[edata[e0 + t - 1]]
                end
                xp[f + k - 1] -= s
            end
        end
        do_ = diagptr[j]
        # unit-upper backward solve (diagonal is 1)
        for k in w:-1:1
            s = zero(T)
            for i in (k + 1):w
                s += conj(diag[do_ + (k - 1) * w + (i - 1)]) * xp[f + i - 1]
            end
            xp[f + k - 1] -= s
        end
    end

    return xp
end

function _solve_simplicial_ldl!(F::LdltSimplicialFactor, bp::AbstractVector)
    L = F.L
    D = F.D
    n = size(L, 1)
    Lp = L.colptr
    Li = L.rowval
    Lx = L.nzval

    # Forward: L y = bp (unit lower diagonal).
    @inbounds for j in 1:n
        yj = bp[j]
        for p in (Lp[j] + 1):(Lp[j + 1] - 1)
            bp[Li[p]] -= Lx[p] * yj
        end
    end
    # Diagonal scaling.
    @inbounds for j in 1:n
        bp[j] /= D[j]
    end
    # Backward: Lᴴ x = bp (unit upper diagonal).
    @inbounds for j in n:-1:1
        s = zero(eltype(bp))
        @simd for p in (Lp[j] + 1):(Lp[j + 1] - 1)
            s += conj(Lx[p]) * bp[Li[p]]
        end
        bp[j] -= s
    end
    return bp
end

function ldiv!(F::AbstractLdlt, b::AbstractVector; parallel=:auto)
    p = _ldlt_p(F)
    bp = b[p]
    if F isa LdltSimplicialFactor
        _solve_simplicial_ldl!(F, bp)
    elseif F isa LdltBunchKaufmanFactor
        _solve_bk_ldlt!(F, bp)
    else
        _solve_supernodal_ldl!(F, bp, _resolve_parallel(parallel))
    end
    @inbounds for k in 1:length(p)
        b[p[k]] = bp[k]
    end
    return b
end

function ldiv!(F::AbstractLdlt, B::AbstractMatrix; parallel=:auto)
    enabled = _resolve_parallel(parallel)
    _parfor(1:size(B, 2), enabled) do c
        return _ldlt_col!(F, view(B, :, c), enabled)
    end
    return B
end

function _ldlt_col!(F::AbstractLdlt, b, enabled)
    p = _ldlt_p(F)
    bp = b[p]
    if F isa LdltSimplicialFactor
        _solve_simplicial_ldl!(F, bp)
    elseif F isa LdltBunchKaufmanFactor
        _solve_bk_ldlt!(F, bp)
    else
        _solve_supernodal_ldl!(F, bp, enabled)
    end
    @inbounds for k in 1:length(p)
        b[p[k]] = bp[k]
    end
    return b
end

function Base.:\(F::AbstractLdlt, b::AbstractVecOrMat; parallel=:auto)
    return ldiv!(F, _promote_rhs(F, b); parallel=parallel)
end

# Bunch–Kaufman solve: L y = bp, D z = y (1×1 / 2×2 blocks), Lᴴ x = z.
function _solve_bk_ldlt!(F::LdltBunchKaufmanFactor, bp::AbstractVector)
    L = F.L
    n = size(L, 1)
    Lp = L.colptr
    Li = L.rowval
    Lx = L.nzval

    # forward: L y = bp (L unit lower; pivots are on the diagonal)
    @inbounds for j in 1:n
        yj = bp[j]
        for p in (Lp[j] + 1):(Lp[j + 1] - 1)
            bp[Li[p]] -= Lx[p] * yj
        end
    end
    # diagonal-block solve: D z = y
    @inbounds begin
        k = 1
        while k <= n
            if !F.block2[k]
                bp[k] /= F.Ddiag[k]
                k += 1
            else
                a = F.Ddiag[k]
                b = F.Dsub[k]
                c = F.Ddiag[k + 1]
                det = a * c - abs2(b)
                detinv = inv(det)
                yk = bp[k]
                yk1 = bp[k + 1]
                bp[k] = (c * yk - conj(b) * yk1) * detinv
                bp[k + 1] = (a * yk1 - b * yk) * detinv
                k += 2
            end
        end
    end
    # backward: Lᴴ x = z (Lᴴ unit upper)
    @inbounds for j in n:-1:1
        s = zero(eltype(bp))
        @simd for p in (Lp[j] + 1):(Lp[j + 1] - 1)
            s += conj(Lx[p]) * bp[Li[p]]
        end
        bp[j] -= s
    end
    return bp
end

_ldlt_p(F::LdltSimplicialFactor) = F.p
_ldlt_p(F::LdltFactor) = F.p
_ldlt_p(F::LdltBunchKaufmanFactor) = F.p
_ldlt_ip(F::LdltSimplicialFactor) = F.ip
_ldlt_ip(F::LdltFactor) = F.ip
_ldlt_ip(F::LdltBunchKaufmanFactor) = F.ip

perm(F::LdltSimplicialFactor) = F.p
perm(F::LdltFactor) = F.p
perm(F::LdltBunchKaufmanFactor) = F.p

Base.size(F::LdltFactor) = (F.n, F.n)
Base.size(F::LdltFactor, d::Integer) = d == 1 || d == 2 ? F.n : 1
Base.size(F::LdltSimplicialFactor) = size(F.L)
Base.size(F::LdltSimplicialFactor, d::Integer) = size(F.L, d)
Base.size(F::LdltBunchKaufmanFactor) = size(F.L)
Base.size(F::LdltBunchKaufmanFactor, d::Integer) = size(F.L, d)

function Base.Matrix(F::LdltSimplicialFactor)
    # Reconstruct L * D * L' as the (unit-lower) L times D is not needed here;
    # return the assembled symmetric factor A[p,p] = L D L'.
    L = Matrix(F.L)
    D = F.D
    return L * Diagonal(D) * L'
end

function Base.Matrix(F::LdltFactor)
    n = F.n
    T = eltype(F)
    L = fill!(Matrix{T}(undef, n, n), zero(T))
    @inbounds for j in eachindex(F.firstcol)
        f = F.firstcol[j]
        l = F.lastcol[j]
        w = l - f + 1
        Dd = _diag_block(F, j)
        for jj in f:l, ii in jj:l
            L[ii, jj] = Dd[ii - f + 1, jj - f + 1]
        end
        Doff = _offdiag_block(F, j)
        for (idx, r) in enumerate(F.extrows[j])
            for jj in f:l
                L[r, jj] = Doff[idx, jj - f + 1]
            end
        end
    end
    # L is unit lower with D on the diagonal; expand to the assembled factor
    for j in 1:n
        L[j, j] = one(T)
    end
    D = [
        _diag_block(F, j)[k, k] for j in eachindex(F.firstcol) for
        k in 1:(F.lastcol[j] - F.firstcol[j] + 1)
    ]
    return L * Diagonal(D) * L'
end

factor_nnz(F::LdltSimplicialFactor) = nnz(F.L) + length(F.D)
function factor_nnz(F::LdltBunchKaufmanFactor)
    return nnz(F.L) + length(F.Ddiag) + count(identity, F.block2)
end

function Base.Matrix(F::LdltBunchKaufmanFactor)
    L = Matrix(F.L)
    n = length(F.Ddiag)
    D = fill!(Matrix{eltype(F)}(undef, n, n), zero(eltype(F)))
    for k in 1:n
        D[k, k] = F.Ddiag[k]
        if F.block2[k]
            D[k + 1, k] = F.Dsub[k]
            D[k, k + 1] = conj(F.Dsub[k])
        end
    end
    return L * D * L'
end

function factor_nnz(F::LdltFactor)
    s = 0
    ptr = _diagptr(F)
    optr = _offptr(F)
    for j in 1:(length(ptr) - 1)
        w = F.lastcol[j] - F.firstcol[j] + 1
        s += w * (w + 1) ÷ 2 + (optr[j + 1] - optr[j])
    end
    return s
end

function _ident_matrix(::Type{T}, m::Int, n::Int) where {T}
    M = zeros(T, m, n)
    for i in 1:min(m, n)
        M[i, i] = one(T)
    end
    return M
end
