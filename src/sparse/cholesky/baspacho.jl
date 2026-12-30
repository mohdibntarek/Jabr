# Multifrontal supernodal Cholesky / LDLᵀ factorization (Duff & Reid, 1983;
# BaSpaCho-inspired).
#
# Each supernode assembles a frontal matrix from its diagonal/off-diagonal A
# blocks plus the contribution blocks of its children (extend-add), factors the
# dense diagonal block, and passes its Schur complement up the assembly tree.
#
# The factorization is level-scheduled: each level (leaves first) is processed
# in parallel. A supernode reads only its children's (already finalized)
# contribution blocks and writes only its own blocks, so the result is
# bit-for-bit identical to the serial loop.
#
# Diagonal/off-diagonal blocks are written directly into the preallocated flat
# buffers (no per-supernode allocation, no final packing pass).
#
# The Cholesky (D ≡ identity) and LDLᵀ variants share one implementation
# parameterized by `AbstractFactorStyle`; the numeric tail (diagonal-block
# kernel + off-diagonal solve + Schur update) and the returned factor type are
# dispatched on the style.

function baspacho_cholesky(
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    enabled::Bool,
    check::Bool=true,
    blas::Symbol=:auto,
)
    return _baspacho_factorize(CholStyle(), Ap, sym, p, enabled, check, blas)
end

function _baspacho_factorize(
    style::AbstractFactorStyle,
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    enabled::Bool,
    check,
    blas::Symbol=:auto,
)
    n = sym.n
    T = eltype(Ap)

    setup = children_setup(sym, sym.fund_first, sym.fund_last, sym.fund_col2super)
    firstcol = setup.firstcol
    lastcol = setup.lastcol
    extrows = setup.extrows
    childrensuper = setup.childrensuper
    level_buckets = setup.level_buckets
    cextpos = _baspacho_extpos(setup)
    ns = length(firstcol)

    dbuf, obuf, diagptr, offptr = _supernodal_buffers(firstcol, lastcol, extrows, T)
    contrib = Vector{_contrib_eltype(T)}(nothing, ns)

    _level_loop =
        () -> begin
            for lev in 1:length(level_buckets)
                _parfor(level_buckets[lev], enabled) do j
                    return _baspacho_supernode!(
                        style,
                        j,
                        Ap,
                        firstcol,
                        lastcol,
                        extrows,
                        childrensuper,
                        cextpos,
                        dbuf,
                        obuf,
                        diagptr,
                        offptr,
                        contrib,
                        check,
                        !enabled,
                    )
                end
            end
        end

    # No `try/finally` (it would block Mooncake from compiling a rule through the
    # factorization, see `_with_single_blas`): the scratch arena is released on
    # the normal path. An unexpected exception leaves the task-local buffer
    # un-reset; the next factorization call reuses and resets it.
    _with_blas(_level_loop, _super_blas_single(blas))
    _release_bump_buffer!()

    pp = Vector{Int}(p)
    FT = _baspacho_factor_type(style)
    return FT{T}(
        n,
        Vector{Int}(firstcol),
        Vector{Int}(lastcol),
        extrows,
        dbuf,
        obuf,
        diagptr,
        offptr,
        pp,
        invperm(pp),
    )
end

# Extend-add a child contribution block `Cc` (over the child's external rows
# `Ec`) into the parent supernode `j`'s blocks: internal↔internal entries update
# `Dd`, external↔internal update `Doff`, and external↔external update `Cb`
# (the internal↔external upper entries are never read and are skipped). The
# child's external-row → parent positions are precomputed in `cextpos`.
function _baspacho_supernode!(
    style::AbstractFactorStyle,
    j::Int,
    Ap::SparseMatrixCSC,
    firstcol,
    lastcol,
    extrows,
    childrensuper,
    cextpos,
    dbuf,
    obuf,
    diagptr,
    offptr,
    contrib,
    check,
    use_bumper::Bool=true,
)
    T = eltype(Ap)
    f = firstcol[j]
    l = lastcol[j]
    E = extrows[j]
    m = length(E)

    Dd = _diag_view(dbuf, diagptr, firstcol, lastcol, j)
    Doff = _off_view(obuf, offptr, extrows, firstcol, lastcol, j)
    _diag_lower!(Dd, Ap, f, l)
    _offdiag_block!(Doff, Ap, E, f, l)
    Cb = if m == 0
        Matrix{T}(undef, 0, 0)
    else
        (
            if use_bumper
                _bump_matrix_strided!(T, m, m)
            else
                fill!(Matrix{T}(undef, m, m), zero(T))
            end
        )
    end

    for c in childrensuper[j]
        Cc = contrib[c]
        Cc === nothing && continue
        Ec = extrows[c]
        mc = length(Ec)
        ep = cextpos[c]
        b = mc - length(ep)

        # internal↔internal -> Dd
        for jj in 1:b, ii in 1:b
            Dd[Ec[ii] - f + 1, Ec[jj] - f + 1] += Cc[ii, jj]
        end
        # external↔internal -> Doff
        for jj in 1:b, ii in (b + 1):mc
            Doff[ep[ii - b], Ec[jj] - f + 1] += Cc[ii, jj]
        end
        # external↔external -> Cb
        for jj in (b + 1):mc, ii in (b + 1):mc
            Cb[ep[ii - b], ep[jj - b]] += Cc[ii, jj]
        end
    end

    _baspacho_numeric!(style, Dd, Doff, Cb, T, m, check, j, contrib)
    return nothing
end

# Cholesky numeric tail: factor Dd = Ld·Ld', solve Loff, and form the Schur
# complement F_EE - Loff·Loffᴴ.
function _baspacho_numeric!(::CholStyle, Dd, Doff, Cb, T, m, check, j, contrib)
    chol_lower!(Dd; check=check)
    if m > 0
        offdiag_solve!(Doff, Dd)
        _smul!(Cb, Doff, adjoint(Doff), -one(T), one(T))
        contrib[j] = Cb
    end
    return nothing
end

# LDLᵀ numeric tail: factor Dd = Ld·diag(D)·Ld', solve Loff, and form the Schur
# complement F_EE - Loff·diag(D)·Loffᴴ.
function _baspacho_numeric!(::LdltStyle, Dd, Doff, Cb, T, m, check, j, contrib)
    ldl_lower!(Dd)
    if m > 0
        offdiag_solve_ldl!(Doff, Dd)
        _smul!(Cb, Doff * Diagonal(diag(Dd)), adjoint(Doff), -one(T), one(T))
        contrib[j] = Cb
    end
    return nothing
end

_baspacho_factor_type(::CholStyle) = BaspachoFactor
_baspacho_factor_type(::LdltStyle) = LdltFactor
