# Factor accessors built on the factorizations: diagonal/permutation helpers,
# determinant/log-determinant accessors and cheap condition estimates.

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

# Sign (±1) of a permutation, via cycle parity.
function _perm_sign(p::AbstractVector{<:Integer})
    n = length(p)
    seen = falses(n)
    s = 1
    for i in 1:n
        seen[i] && continue
        len = 0
        j = i
        while !seen[j]
            seen[j] = true
            j = p[j]
            len += 1
        end
        isodd(len - 1) && (s = -s)
    end
    return s
end

# --- status --------------------------------------------------------------------

# `issuccess(F)` (as `LinearAlgebra`): a sparse factor is only returned once the
# factorization has succeeded; with `check = false` a failure returns a
# `FailedSparseFactor` instead of throwing.
function issuccess(
    ::Union{
        AbstractNativeLinearAlgebra,
        LuFactor,
        KluFactor,
        QrFactor,
        LqFactor,
        WideQrFactor,
        SparseTriangular,
    },
)
    return true
end
# A Bunch–Kaufman factor of an exactly singular matrix is returned (for its
# `inertia`/`rank`), but is not a success: solving with it throws.
issuccess(F::LdltBunchKaufmanFactor) = _bk_singular_pivot(F) == 0
issuccess(F::_SparseAdjOrTrans) = issuccess(parent(F))
issuccess(::FailedSparseFactor) = false

# --- determinant -------------------------------------------------------------

# log|det| and sign for the square factorizations (Cholesky/LDLᵀ/LU). Returns
# `(log|det|, sign)`; the sign is ±1 for real, a unit phase for complex.
function _logabsdet_diag(d::AbstractVector, sgn::Number)
    T = eltype(d)
    logd = zero(real(float(T)))  # also well-defined for an empty (n = 0) factor
    s = float(one(T)) * sgn
    for v in d
        a = abs(v)
        iszero(a) && return (oftype(logd, -Inf), zero(s))
        logd += log(a)
        s *= v / a
    end
    return (logd, s)
end

"""
    logabsdet(F) -> (log|det|, sign)

`logabsdet` for the square factorizations (`LuFactor`, `KluFactor`, the LDLᵀ
factors, and the Cholesky factors): `log|det(A)|` and its sign, read straight
off the factor's diagonal (and, for LU, the permutation sign) with no extra
factorization. `det` and `logdet` are the corresponding convenience accessors.
"""
function logabsdet(F::LuFactor)
    d = _diag_of(F.U)
    logd, s = _logabsdet_diag(d, _perm_sign(F.p) * _perm_sign(F.q))
    # The LU factors satisfy Â = R·A·C with Â[p,q] ≈ L·U and L unit-diagonal, so
    # det(A) = det(U)·sign(p)·sign(q) / (det(R)·det(C)).
    return _logabsdet_unscale(logd, s, F.R, F.C)
end

# Divide `(log|d|, sign)` by the scaling determinants `det(R)·det(C)`.
function _logabsdet_unscale(logd, s, R::AbstractVector, C::AbstractVector)
    for r in R
        a = abs(r)
        iszero(a) && return (oftype(logd, -Inf), zero(s))
        logd -= log(a)
        s *= r / a
    end
    for c in C
        a = abs(c)
        iszero(a) && return (oftype(logd, -Inf), zero(s))
        logd -= log(a)
        s *= c / a
    end
    return (logd, s)
end

# KLU: Â = R·A·C with Â[p, q] block upper-triangular, so det(Â) is
# sign(p)·sign(q)·∏ det(diagonal block) and det(A) = det(Â) / (det(R)·det(C)).
# Each block factor is of the block with its columns in the per-block AMD order
# `invperm(F.blkiq[k])` (not part of `F.q`), whose sign enters as well.
function logabsdet(F::KluFactor)
    T = eltype(F.R)
    logd = zero(real(float(T)))
    s = float(one(T)) * (_perm_sign(F.p) * _perm_sign(F.q))
    for (k, blk) in enumerate(F.blocks)
        lb, sb = logabsdet(blk)
        iszero(sb) && return (oftype(logd, -Inf), zero(s))
        logd += lb
        s *= sb * _perm_sign(F.blkiq[k])
    end
    return _logabsdet_unscale(logd, s, F.R, F.C)
end
logabsdet(F::LdltSimplicialFactor) = _logabsdet_diag(getfield(F, :D), 1)

function logabsdet(F::LdltFactor)
    d = eltype(F)[]
    for j in eachindex(F.firstcol)
        Ld = _diag_block(F, j)
        for k in 1:size(Ld, 1)
            push!(d, Ld[k, k])
        end
    end
    return _logabsdet_diag(d, 1)
end

function logabsdet(F::LdltBunchKaufmanFactor)
    n = size(F, 1)
    logd = zero(real(float(eltype(F))))
    s = float(one(eltype(F)))
    k = 1
    while k <= n
        if F.block2[k]
            # 2×2 block [[a, b̄], [b, c]]
            a = F.Ddiag[k]
            c = F.Ddiag[k + 1]
            b = F.Dsub[k]
            # det = s²·dval with the overflow-safe scaled determinant (see
            # `_bk2_scaled`).
            sc, _, _, _, dval = _bk2_scaled(a, b, c)
            # A singular block contributes a zero eigenvalue: det = 0, so
            # log|det| = -Inf and the sign is zero (no NaN from 0/0).
            iszero(dval) && return (oftype(logd, -Inf), zero(s))
            logd += log(abs(dval)) + 2 * log(sc)
            s *= dval / abs(dval)
            k += 2
        else
            dval = F.Ddiag[k]
            iszero(dval) && return (oftype(logd, -Inf), zero(s))
            logd += log(abs(dval))
            s *= dval / abs(dval)
            k += 1
        end
    end
    return (logd, s)
end

# Cholesky: det(A) = ∏ diag(L)².
function logabsdet(F::SimplicialFactor)
    d = _diag_of(F.L)
    logd, s = _logabsdet_diag(d, 1)
    return (2 * logd, s * s)
end

function logabsdet(F::AbstractSupernodal)
    T = eltype(F)
    logd = zero(real(float(T)))
    s = float(one(T))
    for j in eachindex(_firstcol(F))
        Ld = _diag_block(F, j)
        for k in 1:size(Ld, 1)
            v = Ld[k, k]
            a = abs(v)
            iszero(a) && return (oftype(logd, -Inf), zero(s))
            logd += 2 * log(a)
            s *= (v / a)^2
        end
    end
    return (logd, s)
end

function det(F::Union{LuFactor,KluFactor,AbstractLdlt,SimplicialFactor,AbstractSupernodal})
    l, s = logabsdet(F)
    return isfinite(l) ? s * exp(l) : s * zero(exp(l))
end

# Determinants of the lazy `transpose(F)` / `F'` wrappers of a square factor:
# `det(Aᵀ) = det(A)` and `det(Aᴴ) = conj(det(A))`.
const _SparseDetParent = Union{
    LuFactor,KluFactor,SparseTriangular,AbstractLdlt,SimplicialFactor,AbstractSupernodal
}
det(A::SparseTransposeFactor{<:Any,<:_SparseDetParent}) = det(parent(A))
det(A::SparseAdjointFactor{<:Any,<:_SparseDetParent}) = conj(det(parent(A)))
logabsdet(A::SparseTransposeFactor{<:Any,<:_SparseDetParent}) = logabsdet(parent(A))
function logabsdet(A::SparseAdjointFactor{<:Any,<:_SparseDetParent})
    l, s = logabsdet(parent(A))
    return (l, conj(s))
end
logdet(A::SparseTransposeFactor{<:Any,<:_SparseDetParent}) = logdet(parent(A))
logdet(A::SparseAdjointFactor{<:Any,<:_SparseDetParent}) = conj(logdet(parent(A)))

# `logdet(F) = log(det(F))` as in LinearAlgebra: a negative real determinant
# throws `DomainError` and a complex LU determinant gives a complex logarithm.
function logdet(F::Union{LuFactor,KluFactor})
    l, s = logabsdet(F)
    return l + log(s)
end
# Hermitian (LDLᴴ) factors have a real determinant (the sign is real up to
# rounding, so its real part is used); Cholesky factors a positive one. As for
# a complex `Matrix`, a complex factor's negative determinant has a complex log.
function logdet(F::AbstractLdlt)
    l, s = logabsdet(F)
    return s isa Real ? l + log(s) : l + log(complex(real(s)))
end
logdet(F::Union{SimplicialFactor,AbstractSupernodal}) = logabsdet(F)[1]

# --- condition estimate ------------------------------------------------------

"""
    condition(F) -> Real

A cheap condition-number estimate for a factorization, computed as the ratio of
the largest to smallest diagonal magnitude of the triangular factor (`max|dᵢ| /
min|dᵢ|`, squared for Cholesky since `A = L Lᴴ`). This is a lower bound on the
2-norm condition number; exact for diagonal matrices, and `Inf` for exactly
singular factors. Available for `QrFactor`, `LuFactor`, `SimplicialFactor`, and
the `AbstractLdlt` factorizations.

See also `LinearAlgebra.cond` on the dense factors.
"""
function condition(F::QrFactor)
    # Crude 2-norm condition estimate: σmax/σmin ≈ max|diag|/min|diag| of the
    # triangular factor (the diagonal ratio is a lower bound on the true value).
    d = _diag_of(F.R)
    dmax = maximum(abs, d; init=zero(real(eltype(F.R))))
    dmin = minimum(abs, d; init=dmax)
    dmin == 0 && return Inf
    return dmax / dmin # COV_EXCL_LINE
end

function condition(F::LuFactor)
    d = _diag_of(F.U)
    dmax = maximum(abs, d; init=zero(real(eltype(F.U))))
    dmin = minimum(abs, d; init=dmax)
    dmin == 0 && return Inf
    return dmax / dmin
end

function condition(F::KluFactor)
    c = zero(real(eltype(F)))
    for blk in F.blocks
        b = condition(blk)
        b > c && (c = b)
    end
    return c
end

function condition(F::SimplicialFactor)
    d = _diag_of(F.L)
    dmax = maximum(abs, d; init=zero(real(eltype(F.L))))
    dmin = minimum(abs, d; init=dmax)
    dmin == 0 && return Inf
    return (dmax / dmin)^2
end

# Packed supernodal Cholesky factors: same diagonal-ratio lower bound as the
# simplicial factor, read from the diagonal blocks' diagonal entries.
function condition(F::AbstractSupernodal)
    firstcol = _firstcol(F)
    lastcol = _lastcol(F)
    diag = getfield(F, :diag)
    diagptr = getfield(F, :diagptr)::Vector{Int}
    T = eltype(diag)
    dmax = zero(real(T))
    dmin = typemax(real(T))
    @inbounds for j in 1:length(firstcol)
        w = lastcol[j] - firstcol[j] + 1
        base = diagptr[j]
        for k in 1:w
            a = abs(diag[base + (k - 1) * w + (k - 1)])
            a > dmax && (dmax = a)
            a < dmin && (dmin = a)
        end
    end
    dmin == 0 && return Inf
    return (dmax / dmin)^2
end

# Eigenvalue magnitudes `(|λ_big|, |λ_small|)` of a Hermitian 2×2 block
# `[a b̄; b c]`, from the scaled block (`_bk2_scaled`, no overflow): the small
# one as `|det|/|λ_big|` (no cancellation).
function _bk2_eigabs(a, b, c)
    s, a_s, b_s, c_s, dets = _bk2_scaled(real(a), b, real(c))
    m = (a_s + c_s) / 2
    r = hypot((a_s - c_s) / 2, abs(b_s))
    big = abs(m) + r
    iszero(big) && return (zero(big), zero(big))
    return (big * s, (abs(dets) / big) * s)
end

function condition(F::AbstractLdlt)
    (p, nz, z) = inertia(F)
    z > 0 && return Inf
    # diagonal ratio of D (crude)
    d = F isa LdltSimplicialFactor ? abs.(getfield(F, :D)) : real(eltype(F))[]
    if F isa LdltFactor
        for j in eachindex(F.firstcol) # COV_EXCL_LINE
            Ld = _diag_block(F, j) # COV_EXCL_LINE
            for k in 1:size(Ld, 1) # COV_EXCL_LINE
                push!(d, abs(Ld[k, k])) # COV_EXCL_LINE
            end # COV_EXCL_LINE
        end # COV_EXCL_LINE
    elseif !(F isa LdltSimplicialFactor)
        # Bunch–Kaufman: the eigenvalue magnitudes of each 1×1/2×2 block (the
        # diagonal of a 2×2 block can be zero, e.g. `[0 b̄; b 0]`, which gave
        # `NaN`/`Inf` for a nonsingular factor).
        k = 1
        while k <= size(F, 1)
            if F.block2[k]
                λ1, λ2 = _bk2_eigabs(F.Ddiag[k], F.Dsub[k], F.Ddiag[k + 1])
                push!(d, λ1, λ2)
                k += 2
            else
                push!(d, abs(F.Ddiag[k]))
                k += 1
            end
        end
    end
    isempty(d) && return 1.0
    return maximum(d) / minimum(d)
end
