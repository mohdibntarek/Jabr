# Simplicial (column-by-column) left-looking Cholesky / LDLᵀ factorization.
#
# This is the simplest complete backend and serves as an independent correctness
# reference for the supernodal implementations.
#
# The left-looking update uses the full nonzero row pattern of L (obtained from
# the transposed symbolic structure), not just the elimination-tree children.
#
# The Cholesky and LDLᵀ variants share one implementation parameterized by
# `AbstractFactorStyle`; only the per-column finalization (pivot/check/tol vs
# unit-L + diagonal D) and the returned factor type differ.

"""
    simplicial_cholesky(Ap, sym, p, check = true, tol = 0.0) -> SimplicialFactor

Factor the already-permuted symmetric positive-definite matrix `Ap` (whose
symbolic structure is `sym`) as `Ap ≈ L * L'`, storing `L` as a `SparseMatrixCSC`.

`check` controls positive-definiteness validation: when `true`, a non-positive
pivot throws `PosDefException(k)`; when `false`, `sqrt(abs(·))` is used so the
factorization completes without throwing.

`tol > 0` gives an incomplete (threshold) Cholesky: off-diagonal entries of `L`
with magnitude below `tol` are dropped, so `Ap ≈ L * L'` only approximately
(the symbolic fill pattern is still complete — ICT).
"""
function simplicial_cholesky(
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    check::Bool=true,
    tol::Real=0.0,
)
    return _simplicial_factorize(CholStyle(), Ap, sym, p, check, tol)
end

# Working index type for the simplicial numeric kernel: 32-bit when the matrix
# order fits in `Int32`, the stored nonzero count fits strictly below
# `typemax(Int32)` (`length(Li) + 1` is the largest `Lp` value, so the strict
# bound keeps that `+1` representable), and the O(nnzL) index conversion is
# amortized by the numeric work. The first `2^17` entries are always taken
# (measured wins up to 1.36x at `nnzL >= 167k`). Below that floor the numeric
# work `W = sum(colcount.^2)` (the update loop's FMA count) has to pay the
# conversion back, so the gate requires the weighted average column count
# `W / nnzL >= 80` (with an absolute `2^15` floor). Measured sub-floor wins:
# elast3d_6 (`W/nnzL = 117.5`, 1.03-1.16x) and lap3d_12 (107.7, 1.01-1.13x);
# the nearest excluded case is elast2d_32 (59.4) and arrowheads are 2.0.
@inline function _simplicial_idx_type(n::Integer, nnz::Integer, colcount::Vector{Int})
    (n <= typemax(Int32) && nnz < typemax(Int32)) || return Int
    nnz >= 2^17 && return Int32
    return (nnz >= 2^15 && sum(abs2, colcount) >= 80 * nnz) ? Int32 : Int
end

function _simplicial_factorize(
    style::AbstractFactorStyle,
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    check,
    tol,
)
    return _simplicial_factorize_idx(
        style,
        Ap,
        sym,
        p,
        check,
        tol,
        _simplicial_idx_type(size(Ap, 1), length(sym.Li), sym.colcount),
    )
end

# Type-parameterized numeric worker shared by Cholesky and LDLᵀ. `Idx` is `Int32`
# or `Int`; the arithmetic is index-type-independent, so both workers produce
# bitwise-identical factors (the same `muladd` calls in the same order).
function _simplicial_factorize_idx(
    style::AbstractFactorStyle,
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    check,
    tol,
    ::Type{Idx},
) where {Idx}
    n = sym.n
    # Working copies of the symbolic structure in the index type: the numeric
    # kernel's hot loops index `Lp`/`Li` (and the transposed row structure)
    # millions of times, and narrower indices halve that traffic. `_simplicial_factor`
    # needs `Vector{Int}` CSC arrays, so the structure is converted back once below
    # (a no-op for `Idx == Int`, which reuses the symbolic arrays uncopied).
    Lp = convert(Vector{Idx}, sym.Lp)
    Li = convert(Vector{Idx}, sym.Li)

    T = eltype(Ap)
    Lx = Vector{T}(undef, length(Li))
    D = style isa CholStyle ? T[] : Vector{T}(undef, n)
    x = _acquire_scratch(T, :simplicial_x, n)
    @inbounds for i in 1:n
        x[i] = zero(T)
    end

    # Transpose of the symbolic structure: rowptr/rowcols give, for each row k,
    # the columns j <= k with L[k, j] != 0. This depends only on `sym` and is
    # cached there so repeated refactorizations skip the O(nnz(L)) rebuild.
    cache = sym.simplicial_cache[]
    if cache !== nothing && cache[1] === Idx
        rowptr = cache[2]::Vector{Idx}
        rowcols = cache[3]::Vector{Idx}
        rowpos = cache[4]::Vector{Idx}
    else
        rowptr = zeros(Idx, n + 1)
        @inbounds for j in 1:n
            for q in Lp[j]:(Lp[j + 1] - one(Idx))
                rowptr[Li[q] + one(Idx)] += one(Idx)
            end
        end
        rowptr[1] = one(Idx)
        @inbounds for k in 1:n
            rowptr[k + 1] += rowptr[k]
        end
        rowcols = zeros(Idx, rowptr[n + 1] - 1)
        rowpos = zeros(Idx, rowptr[n + 1] - 1)
        fillptr = copy(rowptr)
        @inbounds for j in 1:n, q in Lp[j]:(Lp[j + 1] - one(Idx))
            i = Li[q]
            fi = fillptr[i]
            rowcols[fi] = Idx(j)
            rowpos[fi] = q
            fillptr[i] = fi + one(Idx)
        end
        sym.simplicial_cache[] = (Idx, rowptr, rowcols, rowpos)
    end

    colptr = Ap.colptr
    rowval = Ap.rowval
    nzval = Ap.nzval

    @inbounds for k in 1:n
        for pidx in colptr[k]:(colptr[k + 1] - 1)
            i = rowval[pidx]
            i >= k || continue
            x[i] = nzval[pidx]
        end

        for q in rowptr[k]:(rowptr[k + 1] - one(Idx))
            j = rowcols[q]
            j < k || continue
            # `rowpos[q]` is the (precomputed) position of row `k` in column `j`,
            # avoiding the O(colcount) linear scan of the old code.
            pstart = rowpos[q]
            lkj = Lx[pstart]
            iszero(lkj) && continue
            c = _simplicial_Dj(style, D, j, T) * conj(lkj)
            pend = Lp[j + one(Idx)]
            if T <: Real
                if tol > 0
                    for p in pstart:(pend - one(Idx))
                        l = Lx[p]
                        iszero(l) && continue
                        x[Li[p]] = muladd(-l, c, x[Li[p]])
                    end
                else
                    pp = pstart
                    p1 = pend - one(Idx)
                    while pp + 3 <= p1
                        i0 = Li[pp]
                        i1 = Li[pp + 1]
                        i2 = Li[pp + 2]
                        i3 = Li[pp + 3]
                        x[i0] = muladd(-Lx[pp], c, x[i0])
                        x[i1] = muladd(-Lx[pp + 1], c, x[i1])
                        x[i2] = muladd(-Lx[pp + 2], c, x[i2])
                        x[i3] = muladd(-Lx[pp + 3], c, x[i3])
                        pp += 4
                    end
                    while pp <= p1
                        x[Li[pp]] = muladd(-Lx[pp], c, x[Li[pp]])
                        pp += 1
                    end
                end
            else
                if tol > 0
                    for p in pstart:(pend - one(Idx))
                        l = Lx[p]
                        iszero(l) && continue
                        x[Li[p]] -= l * c
                    end
                else
                    for p in pstart:(pend - one(Idx))
                        x[Li[p]] -= Lx[p] * c
                    end
                end
            end
        end

        _simplicial_finalize!(style, x, Lx, D, k, check, tol, Lp, Li)
    end

    Lpi = Idx === Int ? Lp : convert(Vector{Int}, Lp)
    Lii = Idx === Int ? Li : convert(Vector{Int}, Li)
    _release_scratch!(T, :simplicial_x, x)
    return _simplicial_factor(style, n, Lpi, Lii, Lx, D, p, sym)
end

# The diagonal "entry" of the LDLᵀ D used in the update: 1 for Cholesky (D ≡ I),
# D[j] for LDLᵀ.
_simplicial_Dj(::CholStyle, D, j, T) = one(T)
_simplicial_Dj(::LdltStyle, D, j, T) = D[j]

# Cholesky finalization: pivot `d = sqrt(r)` (with check/tol), L[k,k] = d and
# L[i,k] = x[i]/d (dropped below `tol`).
function _simplicial_finalize!(::CholStyle, x, Lx, D, k, check, tol, Lp, Li)
    T = eltype(x)
    r = real(x[k])
    if r > 0
        d = sqrt(r)
    elseif check
        throw(PosDefException(k))
    else
        d = sqrt(abs(r))
    end
    q0 = Lp[k]
    q1 = Lp[k + 1] - 1
    # Diagonal row k is the first entry of column k (lower-triangular CSC).
    Lx[q0] = d
    x[k] = zero(T)
    invd = one(T) / d
    if tol > 0
        for q in (q0 + 1):q1
            i = Li[q]
            v = x[i] * invd
            Lx[q] = abs(v) < tol ? zero(T) : v
            x[i] = zero(T)
        end
    else
        for q in (q0 + 1):q1
            i = Li[q]
            Lx[q] = x[i] * invd
            x[i] = zero(T)
        end
    end
end

# LDLᵀ finalization: D[k] = x[k], L[k,k] = 1 and L[i,k] = x[i]/D[k]. A zero
# pivot throws (as in the other LDLᵀ backends and dense.jl) instead of silently
# producing Inf off-diagonals.
function _simplicial_finalize!(::LdltStyle, x, Lx, D, k, check, tol, Lp, Li)
    T = eltype(x)
    d = real(x[k])
    D[k] = d
    iszero(d) && throw(SingularException(k))
    q0 = Lp[k]
    q1 = Lp[k + 1] - 1
    Lx[q0] = one(T)
    x[k] = zero(T)
    invd = one(T) / D[k]
    for q in (q0 + 1):q1
        i = Li[q]
        Lx[q] = x[i] * invd
        x[i] = zero(T)
    end
end

function _simplicial_factor(::CholStyle, n, Lp, Li, Lx, D, p, sym)
    return SimplicialFactor(_csc_sorted(n, n, Lp, Li, Lx), p, invperm(p), sym.colcount)
end

function _simplicial_factor(::LdltStyle, n, Lp, Li, Lx, D, p, sym)
    return LdltSimplicialFactor(_csc_sorted(n, n, Lp, Li, Lx), D, p, invperm(p))
end
