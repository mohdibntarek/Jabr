# Shared solve routines and the public solve interface for the simplicial
# Cholesky/LDLᵀ factors, plus factor inspection helpers.

# Packed dense-triangle index helpers (kept for the dense-backed CSC factor
# representation; sparse-backed factors do not use them).
@inline _dense_lower_pos(m::Int, i::Int, j::Int) = ((j - 1) * (2m - j + 2)) ÷ 2 + (i - j) + 1
@inline _dense_upper_pos(i::Int, j::Int) = ((j - 1) * j) ÷ 2 + i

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
        ldiv!(LowerTriangular(M), bp)
        ldiv!(adjoint(LowerTriangular(M)), bp)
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

function _solve_simplicial_ldl!(F::LdltSimplicialFactor, bp::AbstractVector)
    L = F.L
    D = F.D
    n = size(L, 1)
    Lp = L.colptr; Li = L.rowval; Lx = L.nzval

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

# ---------------------------------------------------------------------------
# Public solve interface
# ---------------------------------------------------------------------------

function ldiv!(F::SimplicialFactor, b::AbstractVector; parallel=:auto)
    _resolve_parallel(parallel)
    p = F.p
    bp = b[p]
    _solve_simplicial!(F.L, bp)
    @inbounds for k in 1:length(p)
        b[p[k]] = bp[k]
    end
    return b
end

function ldiv!(F::SimplicialFactor, B::AbstractMatrix; parallel=:auto)
    enabled = _resolve_parallel(parallel)
    _parfor(1:size(B, 2), enabled) do c
        ldiv!(F, view(B, :, c); parallel=:none)
    end
    return B
end

function ldiv!(F::AbstractLdlt, b::AbstractVector; parallel=:auto)
    _resolve_parallel(parallel)
    p = F.p
    bp = b[p]
    if F isa LdltSimplicialFactor
        _solve_simplicial_ldl!(F, bp)
    else
        throw(ArgumentError("unsupported LDLᵀ factor type $(typeof(F))"))
    end
    @inbounds for k in 1:length(p)
        b[p[k]] = bp[k]
    end
    return b
end

function ldiv!(F::AbstractLdlt, B::AbstractMatrix; parallel=:auto)
    enabled = _resolve_parallel(parallel)
    _parfor(1:size(B, 2), enabled) do c
        ldiv!(F, view(B, :, c); parallel=:none)
    end
    return B
end

# Convert the RHS to a promoted element type (factor eltype ⨯ RHS eltype) so a
# factor and RHS of differing types still solve, mirroring LinearAlgebra's
# `\(::Factorization, B)` promotion. The broadcast materializes a concrete
# array, so the subsequent `ldiv!` dispatches statically.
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

Base.Matrix(F::SimplicialFactor) = Matrix(F.L)

function Base.Matrix(F::LdltSimplicialFactor)
    # Assemble the symmetric factor A[p,p] = L D L'.
    L = Matrix(F.L)
    D = F.D
    return L * Diagonal(D) * L'
end

Base.size(F::SimplicialFactor) = size(F.L)
Base.size(F::SimplicialFactor, d::Integer) = size(F.L, d)
Base.size(F::LdltSimplicialFactor) = size(F.L)
Base.size(F::LdltSimplicialFactor, d::Integer) = size(F.L, d)

factor_nnz(F::SimplicialFactor) = nnz(F.L)
factor_nnz(F::LdltSimplicialFactor) = nnz(F.L) + length(F.D)
