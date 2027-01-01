# Numerical rank of the factorization objects.
#
# `rank(F)` extends `rank` to the square/rectangular sparse
# factorization types with an O(nnz) diagonal scan. For QR factors the scan
# honors the rank-revealing threshold `rtol * max|diag(R)|` (`rtol = 0` gives
# the exact count of nonzero pivots).

"""
    rank(F::QrFactor) -> Int

Numerical rank of the matrix of the QR factorization `F`: the number of columns
whose `|R[j,j]|` exceeds the rank-revealing threshold `rtol·max|diag(R)|` (set
via `qr(...; rtol = …)`). The default is `min(m, n)·eps(real(T))` for
`pivot = :rank_revealing` (as `LinearAlgebra.rank`) and `0` (exact detection,
only exactly zero pivots) otherwise.

This diagonal scan is only a true rank estimate when `F` was built with
rank-revealing column pivoting (`qr(A; pivot = :rank_revealing)`), which sorts
`|diag(R)|` monotonically. For a fill-reducing ordering (the default) a
`rtol > 0` threshold is not rank-revealing and a warning is emitted; use
`pivot = :rank_revealing` (or `rtol = 0`) for reliable rank.

`rank` is extended to all the factor types (`LuFactor`, the LDLᵀ
and Cholesky factors, `LqFactor`, …) with an `O(nnz)` diagonal scan.
"""
function rank(F::QrFactor)
    if F.rtol > 0 && !F.rank_revealing
        @warn "rank(F): this QR factor was not built with rank-revealing pivoting, " *
            "so the rtol threshold on |R[j,j]| is not a reliable numerical rank. " *
            "Use qr(A; pivot = :rank_revealing, rtol = …) (or rtol = 0) for reliable rank."
    end
    τ = _qr_rthresh(F, F.rtol)
    if F.R.dense
        r = 0
        @inbounds for j in 1:F.n
            abs(_getindex(F.R, j, j)) > τ && (r += 1)
        end
        return r
    end
    Rp = F.R.colptr
    Ri = F.R.rowval
    Rx = F.R.nzval
    r = 0
    @inbounds for j in 1:F.n
        d = zero(real(eltype(F.R)))
        for p in Rp[j]:(Rp[j + 1] - 1)
            if Ri[p] == j
                d = abs(Rx[p])
                break
            end
        end
        d > τ && (r += 1)
    end
    return r
end

# LU: rank = number of non-zero pivots (diagonal of U).
function rank(F::LuFactor)
    F.U.dense && return count(!iszero, _diag_of(F.U))
    Up = F.U.colptr
    Ui = F.U.rowval
    Ux = F.U.nzval
    r = 0
    @inbounds for j in 1:F.U.n
        for p in Up[j]:(Up[j + 1] - 1)
            if Ui[p] == j
                r += !iszero(Ux[p])
                break
            end
        end
    end
    return r
end

rank(F::KluFactor) = sum(rank(b) for b in F.blocks)

# LDLᵀ: rank = number of non-zero diagonal pivots.
rank(F::LdltSimplicialFactor) = count(!iszero, getfield(F, :D))

function rank(F::LdltFactor)
    r = 0
    for j in eachindex(F.firstcol)
        Ld = _diag_block(F, j)
        for k in 1:size(Ld, 1)
            r += !iszero(Ld[k, k])
        end
    end
    return r
end

# Bunch–Kaufman: rank = n − (number of zero eigenvalues); `_bk_inertia` counts a
# singular 2×2 block as one zero eigenvalue (plus the sign of its leading
# diagonal), and two only for the all-zero block.
rank(F::LdltBunchKaufmanFactor) = size(F, 1) - F.inertia[3]

# Cholesky of an SPD matrix is always full rank.
rank(F::SimplicialFactor) = size(F.L, 1)
rank(F::AbstractSupernodal) = size(F, 1)

# LQ: rank = number of non-zero diagonals of L.
function rank(F::LqFactor)
    Lp = F.L.colptr
    Li = F.L.rowval
    Lx = F.L.nzval
    r = 0
    @inbounds for j in 1:F.m
        for p in Lp[j]:(Lp[j + 1] - 1)
            if Li[p] == j
                r += !iszero(Lx[p])
                break
            end
        end # COV_EXCL_LINE
    end
    return r
end
