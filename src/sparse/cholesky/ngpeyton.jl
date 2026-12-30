# Left-looking supernodal Cholesky / LDLᵀ factorization (Ng & Peyton, 1993).
#
# Each supernode gathers updates from the descendant supernodes whose
# off-diagonal block overlaps its column range (`contrib`, built by
# `contributing_setup` — O(nnz(L)) in total, not the O(Σ|descendants|)
# transitive closure), then performs a dense diagonal-block factorization and a
# dense off-diagonal triangular solve.
#
# This is the "gather" formulation of supernodal factorization; it stores only
# the L factor and no explicit Schur-complement contribution blocks (in contrast
# to the multifrontal backend).
#
# The factorization is level-scheduled: supernodes are grouped by depth in the
# assembly tree, and each level is processed in parallel (supernodes of a single
# level are mutually independent and each writes only its own blocks, so the
# result is bit-for-bit identical to the serial loop).
#
# Blocks are written directly into the preallocated flat `diag`/`offdiag`
# buffers (no per-supernode allocation, no final packing pass), and descendant
# updates use BLAS-3 (syrk/gemm) whenever the rows map contiguously.
#
# The Cholesky and LDLᵀ variants share the level-scheduled driver (parameterized
# by `AbstractFactorStyle`); their gather loops differ (the LDLᵀ update carries
# the diagonal D in the middle) and are kept as separate `_ngpeyton_*_supernode!`
# bodies dispatched by the style.

function ngpeyton_cholesky(
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    enabled::Bool,
    check::Bool=true,
    blas::Symbol=:auto,
)
    return _ngpeyton_factorize(CholStyle(), Ap, sym, p, enabled, check, blas)
end

function _ngpeyton_factorize(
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

    setup = contributing_setup(sym, sym.fund_first, sym.fund_last, sym.fund_col2super)
    firstcol = setup.firstcol
    lastcol = setup.lastcol
    extrows = setup.extrows
    contrib = setup.contrib
    level_buckets = setup.level_buckets

    dbuf, obuf, diagptr, offptr = _supernodal_buffers(firstcol, lastcol, extrows, T)

    _level_loop =
        () -> begin
            for lev in 1:length(level_buckets)
                _parfor(level_buckets[lev], enabled) do j
                    return _ngpeyton_step!(
                        style,
                        j,
                        Ap,
                        firstcol,
                        lastcol,
                        extrows,
                        contrib,
                        dbuf,
                        obuf,
                        diagptr,
                        offptr,
                        check,
                    )
                end
            end
        end
    _with_blas(_level_loop, _super_blas_single(blas))

    pp = Vector{Int}(p)
    FT = _ngpeyton_factor_type(style)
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

function _ngpeyton_step!(
    ::CholStyle,
    j,
    Ap,
    firstcol,
    lastcol,
    extrows,
    contrib,
    dbuf,
    obuf,
    diagptr,
    offptr,
    check,
)
    return _ngpeyton_supernode!(
        j, Ap, firstcol, lastcol, extrows, contrib, dbuf, obuf, diagptr, offptr, check
    )
end

function _ngpeyton_step!(
    ::LdltStyle,
    j,
    Ap,
    firstcol,
    lastcol,
    extrows,
    contrib,
    dbuf,
    obuf,
    diagptr,
    offptr,
    check,
)
    return _ngpeyton_ldlt_supernode!(
        j, Ap, firstcol, lastcol, extrows, contrib, dbuf, obuf, diagptr, offptr
    )
end

function _ngpeyton_supernode!(
    j::Int,
    Ap::SparseMatrixCSC,
    firstcol,
    lastcol,
    extrows,
    contrib,
    dbuf,
    obuf,
    diagptr,
    offptr,
    check::Bool,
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

    cj = contrib[j]
    for q in 1:3:length(cj)
        d = cj[q]
        a = cj[q + 1]
        b = cj[q + 2]
        Ed = extrows[d]
        Ud = _off_view(obuf, offptr, extrows, firstcol, lastcol, d)
        wd = lastcol[d] - firstcol[d] + 1
        len = b - a + 1
        pos_first = Ed[a] - f + 1
        pos_last = Ed[b] - f + 1
        cols_contig = (len == pos_last - pos_first + 1)

        # Diagonal-block update: Dd -= US * USᴴ.
        if cols_contig
            symm_rankk_update!(
                view(Dd, pos_first:pos_last, pos_first:pos_last),
                view(Ud, a:b, :),
                -one(T),
                one(T),
            )
        else
            for r2 in a:b, r1 in r2:b
                s = zero(T)
                @simd for k in 1:wd
                    s += Ud[r1, k] * conj(Ud[r2, k])
                end
                Dd[Ed[r1] - f + 1, Ed[r2] - f + 1] -= s
            end
        end

        # Off-diagonal-block update: Doff -= UT * USᴴ, where UT are the
        # descendant rows that also lie in this supernode's external rows E.
        # (Ed[b+1:end] need not all be in E once supernodes are amalgamated, so
        # the scalar path filters by membership and BLAS-3 requires a full
        # contiguous range.)
        b < length(Ed) || continue
        p_off = searchsortedfirst(E, Ed[b + 1])
        p_end = searchsortedfirst(E, Ed[length(Ed)])
        rows_contig = (
            p_off <= m &&
            E[p_off] == Ed[b + 1] &&
            p_end <= m &&
            E[p_end] == Ed[length(Ed)] &&
            p_end - p_off + 1 == length(Ed) - b
        )
        if cols_contig && rows_contig
            _smul!(
                view(Doff, p_off:p_end, pos_first:pos_last),
                view(Ud, (b + 1):length(Ed), :),
                adjoint(view(Ud, a:b, :)),
                -one(T),
                one(T),
            )
        else
            for ii in (b + 1):length(Ed)
                r = Ed[ii]
                p_i = searchsortedfirst(E, r)
                (p_i <= m && E[p_i] == r) || continue
                for jj in a:b
                    s = zero(T)
                    @simd for k in 1:wd
                        s += Ud[ii, k] * conj(Ud[jj, k])
                    end
                    Doff[p_i, Ed[jj] - f + 1] -= s
                end
            end
        end
    end

    chol_lower!(Dd; check=check)
    if m > 0
        offdiag_solve!(Doff, Dd)
    end
    return nothing
end

function _ngpeyton_ldlt_supernode!(
    j::Int,
    Ap::SparseMatrixCSC,
    firstcol,
    lastcol,
    extrows,
    contrib,
    dbuf,
    obuf,
    diagptr,
    offptr,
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

    cj = contrib[j]
    for q in 1:3:length(cj)
        d = cj[q]
        a = cj[q + 1]
        b = cj[q + 2]
        Ed = extrows[d]
        Ud = _off_view(obuf, offptr, extrows, firstcol, lastcol, d)
        wd = lastcol[d] - firstcol[d] + 1
        len = b - a + 1
        pos_first = Ed[a] - f + 1
        pos_last = Ed[b] - f + 1
        dblk = _diag_view(dbuf, diagptr, firstcol, lastcol, d)  # wd×wd; D on diag
        cols_contig = (len == pos_last - pos_first + 1)

        # diagonal-block update: Dd -= US · diag(D_d) · USᴴ
        if cols_contig && len * wd >= 1024
            USd = view(Ud, a:b, :) * Diagonal(dblk)
            _smul!(
                view(Dd, pos_first:pos_last, pos_first:pos_last),
                USd,
                adjoint(view(Ud, a:b, :)),
                -one(T),
                one(T),
            )
        else
            for r2 in a:b, r1 in r2:b
                s = zero(T)
                @simd for k in 1:wd
                    s += Ud[r1, k] * dblk[k, k] * conj(Ud[r2, k])
                end
                Dd[Ed[r1] - f + 1, Ed[r2] - f + 1] -= s
            end
        end

        # off-diagonal-block update: Doff -= UT · diag(D_d) · USᴴ (only the
        # descendant rows that lie in this supernode's external rows E).
        b < length(Ed) || continue
        p_off = searchsortedfirst(E, Ed[b + 1])
        p_end = searchsortedfirst(E, Ed[length(Ed)])
        rows_contig = (
            p_off <= m &&
            E[p_off] == Ed[b + 1] &&
            p_end <= m &&
            E[p_end] == Ed[length(Ed)] &&
            p_end - p_off + 1 == length(Ed) - b
        )
        if cols_contig && rows_contig && (length(Ed) - b) * wd >= 1024
            UTd = view(Ud, (b + 1):length(Ed), :) * Diagonal(dblk)
            _smul!(
                view(Doff, p_off:p_end, pos_first:pos_last),
                UTd,
                adjoint(view(Ud, a:b, :)),
                -one(T),
                one(T),
            )
        else
            for ii in (b + 1):length(Ed)
                r = Ed[ii]
                p_i = searchsortedfirst(E, r)
                (p_i <= m && E[p_i] == r) || continue
                for jj in a:b
                    s = zero(T)
                    @simd for k in 1:wd
                        s += Ud[ii, k] * dblk[k, k] * conj(Ud[jj, k])
                    end
                    Doff[p_i, Ed[jj] - f + 1] -= s
                end
            end
        end
    end

    ldl_lower!(Dd)
    if m > 0
        offdiag_solve_ldl!(Doff, Dd)
    end
    return nothing
end

_ngpeyton_factor_type(::CholStyle) = NgPeytonFactor
_ngpeyton_factor_type(::LdltStyle) = LdltFactor
