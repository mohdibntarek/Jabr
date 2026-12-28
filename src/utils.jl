# Factor accessors for the simplicial Cholesky/LDLᵀ factors: diagonal helpers,
# determinant/log-determinant accessors, cheap condition estimates and rank.

# Extract the diagonal of a CSC matrix as a dense vector (0 for structurally
# missing entries).
function _diag_of(A::SparseMatrixCSC)
    d = fill!(Vector{eltype(A)}(undef, A.n), zero(eltype(A)))
    if A.dense
        @inbounds for j in 1:A.n
            d[j] = _getindex(A, j, j)
        end
        return d
    end
    @inbounds for j in 1:A.n
        for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            if A.rowval[p] == j
                d[j] = A.nzval[p]
                break
            end
        end
    end
    return d
end

# log|det| and sign/unit phase for a diagonal vector.
function _logabsdet_diag(d::AbstractVector, sgn::Number)
    logd = isempty(d) ? 0.0 : zero(log(abs(first(d))))  # first(d) may be zero; handled below
    s = sgn
    for v in d
        a = abs(v)
        iszero(a) && return (-Inf, zero(s))
        logd += log(a)
        s *= v / a
    end
    return (logd, s)
end

LinearAlgebra.logabsdet(F::LdltSimplicialFactor) = _logabsdet_diag(F.D, 1)

# Cholesky: det(A) = ∏ diag(L)².
function LinearAlgebra.logabsdet(F::SimplicialFactor)
    d = _diag_of(F.L)
    logd, s = _logabsdet_diag(d, 1)
    return (2 * logd, s * s)
end

function LinearAlgebra.det(F::Union{LdltSimplicialFactor,SimplicialFactor})
    l, s = logabsdet(F)
    return isfinite(l) ? s * exp(l) : s * zero(exp(l))
end

LinearAlgebra.logdet(F::Union{LdltSimplicialFactor,SimplicialFactor}) =
    logabsdet(F)[1]

"""
    condition(F) -> Real

A cheap condition-number estimate for a factorization, computed as the ratio of
the largest to smallest diagonal magnitude of the triangular factor
(`max|dᵢ| / min|dᵢ|`, squared for Cholesky since `A = L Lᴴ`). This is a lower
bound on the 2-norm condition number; exact for diagonal matrices, and `Inf`
for exactly singular factors.
"""
function condition(F::SimplicialFactor)
    d = _diag_of(F.L)
    dmax = maximum(abs, d; init = zero(real(eltype(F.L))))
    dmin = minimum(abs, d; init = dmax)
    dmin == 0 && return Inf
    return (dmax / dmin)^2
end

function condition(F::LdltSimplicialFactor)
    d = abs.(F.D)
    isempty(d) && return 1.0
    dmax = maximum(d)
    dmin = minimum(d)
    dmin == 0 && return Inf
    return dmax / dmin
end

# Numerical rank of the factorization objects.
LinearAlgebra.rank(F::LdltSimplicialFactor) = count(!iszero, F.D)
LinearAlgebra.rank(F::SimplicialFactor) = size(F.L, 1)
