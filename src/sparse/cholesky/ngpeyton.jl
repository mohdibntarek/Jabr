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
# updates use BLAS-3 (syrk/gemm) whenever the rows map contiguously; small /
# non-contiguous updates use column-oriented SIMD kernels.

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

# Work gates mirroring the native level-scheduled backend on this host
# (cache-aware whole-problem gate + per-level minimum).
const _NGPEYTON_MIN_PARALLEL_WORK = 5_242_880.0
const _NGPEYTON_MIN_LEVEL_WORK = 65_536.0

function _ngpeyton_ldlt_parallel_levels!(
    Ap::SparseMatrixCSC{T},
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    extrows,
    plan,
    dbuf,
    obuf,
    diagptr::Vector{Int},
    offptr::Vector{Int},
    level_buckets,
    level_work::Vector{Float64},
    maxm::Int,
    maxw::Int,
) where {T}
    nt = Threads.nthreads()
    dworks = [Vector{T}(undef, maxw) for _ in 1:nt]
    works = [Matrix{T}(undef, maxm, maxw) for _ in 1:nt]
    for lev in 1:length(level_buckets)
        buckets = level_buckets[lev]
        if length(buckets) > 1 && level_work[lev] >= _NGPEYTON_MIN_LEVEL_WORK
            _parfor_chunks(length(buckets), true) do t, lo, hi
                local dw, wk, j
                dw = dworks[t]
                wk = works[t]
                @inbounds for idx in lo:hi
                    j = buckets[idx]
                    _ngpeyton_ldlt_supernode!(
                        j,
                        Ap,
                        firstcol,
                        lastcol,
                        extrows,
                        plan,
                        dbuf,
                        obuf,
                        diagptr,
                        offptr,
                        dw,
                        wk,
                    )
                end
            end
        else
            @inbounds for idx in 1:length(buckets)
                j = buckets[idx]
                _ngpeyton_ldlt_supernode!(
                    j,
                    Ap,
                    firstcol,
                    lastcol,
                    extrows,
                    plan,
                    dbuf,
                    obuf,
                    diagptr,
                    offptr,
                    dworks[1],
                    works[1],
                )
            end
        end
    end
    return nothing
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

    # Use the amalgamated supernode partition (`super_first/last`, width >=
    # supernode_min) like the Zig supernodal backend.
    setup = contributing_setup(sym)
    firstcol = setup.firstcol
    lastcol = setup.lastcol
    extrows = setup.extrows
    plan = setup.plan
    level_buckets = setup.level_buckets
    level_work = setup.level_work
    ns = length(firstcol)
    use_threads =
        enabled &&
        Threads.nthreads() > 1 &&
        ns >= 4 &&
        length(level_buckets) >= 2 &&
        setup.parallel_work >= _NGPEYTON_MIN_PARALLEL_WORK

    dbuf, obuf, diagptr, offptr = _supernodal_buffers(firstcol, lastcol, extrows, T)

    is_ldlt = style isa LdltStyle
    maxm = 0
    maxw = 0
    if is_ldlt
        @inbounds for j in 1:ns
            mj = length(extrows[j])
            mj > maxm && (maxm = mj)
            wj = lastcol[j] - firstcol[j] + 1
            wj > maxw && (maxw = wj)
        end
    end
    dwork = is_ldlt ? Vector{T}(undef, maxw) : T[]
    ser_ldlt = is_ldlt && !use_threads
    workbuf = ser_ldlt ? _acquire_scratch(T, :chol_work, maxm * maxw) : T[]
    work = if (ser_ldlt && maxm > 0 && maxw > 0)
        # Alias pooled scratch only for isbits scalars; boxed ones (BigFloat)
        # would bypass the GC write barrier.
        if isbitstype(T)
            unsafe_wrap(Array, pointer(workbuf), (maxm, maxw))
        else
            Matrix{T}(undef, maxm, maxw)
        end
    else
        Matrix{T}(undef, 0, 0)
    end

    if is_ldlt && use_threads
        # LDLᵀ updates use dense panel scratch (`dwork`/`work`); give every
        # chunk its own buffers so level-parallel supernodes never race.
        _with_blas(
            () -> _ngpeyton_ldlt_parallel_levels!(
                Ap,
                firstcol,
                lastcol,
                extrows,
                plan,
                dbuf,
                obuf,
                diagptr,
                offptr,
                level_buckets,
                level_work,
                maxm,
                maxw,
            ),
            _super_blas_single(blas),
        )
    else
        _level_loop =
            () -> begin
                for lev in 1:length(level_buckets)
                    buckets = level_buckets[lev]
                    plev =
                        use_threads &&
                        length(buckets) > 1 &&
                        level_work[lev] >= _NGPEYTON_MIN_LEVEL_WORK
                    _parfor(buckets, plev) do j
                        return _ngpeyton_step!(
                            style,
                            j,
                            Ap,
                            firstcol,
                            lastcol,
                            extrows,
                            plan,
                            dbuf,
                            obuf,
                            diagptr,
                            offptr,
                            check,
                            dwork,
                            work,
                        )
                    end
                end
            end
        GC.@preserve workbuf begin
            _with_blas(_level_loop, _super_blas_single(blas))
        end
    end
    ser_ldlt && _release_scratch!(T, :chol_work, workbuf)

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
    plan,
    dbuf,
    obuf,
    diagptr,
    offptr,
    check,
    dwork,
    work,
)
    return _ngpeyton_supernode!(
        j, Ap, firstcol, lastcol, extrows, plan, dbuf, obuf, diagptr, offptr, check
    )
end

function _ngpeyton_step!(
    ::LdltStyle,
    j,
    Ap,
    firstcol,
    lastcol,
    extrows,
    plan,
    dbuf,
    obuf,
    diagptr,
    offptr,
    check,
    dwork,
    work,
)
    return _ngpeyton_ldlt_supernode!(
        j, Ap, firstcol, lastcol, extrows, plan, dbuf, obuf, diagptr, offptr, dwork, work
    )
end

# Flat-buffer update kernels for the left-looking gather. All destination and
# source blocks live in the packed diag/offdiag buffers; working directly on
# flat offsets avoids SubArray wrappers and lets the inner loops vectorize.
@inline _ngp_dw(::Val{false}, dbuf, ddoff, wd, k) = one(eltype(dbuf))
@inline _ngp_dw(::Val{true}, dbuf, ddoff, wd, k) = real(dbuf[ddoff + (k - 1) * (wd + 1)])
@inline _ngp_conjw(::Val{false}, v, dk) = conj(v)
@inline _ngp_conjw(::Val{true}, v, dk) = conj(v) * dk

function _ngp_diag_update_contig!(
    ldl::Val,
    dbuf::Vector{T},
    doff::Int,
    w::Int,
    pos_first::Int,
    len::Int,
    obuf::Vector{T},
    uoff::Int,
    md::Int,
    a::Int,
    wd::Int,
    ddoff::Int,
) where {T}
    @inbounds for jj in 1:len
        pcol = pos_first + jj - 1
        db = doff + (pcol - 1) * w - 1
        aj = a + jj - 1
        for k in 1:wd
            ub = uoff + (k - 1) * md - 1
            dk = _ngp_dw(ldl, dbuf, ddoff, wd, k)
            c = _ngp_conjw(ldl, obuf[ub + aj], dk)
            # lower-triangle rows: parent positions pos_first+ii-1 for ii >= jj
            @simd for ii in jj:len
                prow = pos_first + ii - 1
                dbuf[db + prow] = muladd(-obuf[ub + a + ii - 1], c, dbuf[db + prow])
            end
        end
    end
    return nothing
end

function _ngp_diag_update_scatter!(
    ldl::Val,
    dbuf::Vector{T},
    doff::Int,
    w::Int,
    f::Int,
    Ed,
    a::Int,
    b::Int,
    obuf::Vector{T},
    uoff::Int,
    md::Int,
    wd::Int,
    ddoff::Int,
) where {T}
    @inbounds for r2 in a:b
        pcol = Ed[r2] - f + 1
        db = doff + (pcol - 1) * w - 1
        for r1 in r2:b
            prow = Ed[r1] - f + 1
            s = zero(T)
            for k in 1:wd
                ub = uoff + (k - 1) * md
                dk = _ngp_dw(ldl, dbuf, ddoff, wd, k)
                s = muladd(obuf[ub + r1 - 1], _ngp_conjw(ldl, obuf[ub + r2 - 1], dk), s)
            end
            dbuf[db + prow] -= s
        end
    end
    return nothing
end

function _ngp_off_update_contig!(
    ldl::Val,
    dbuf::Vector{T},
    obuf::Vector{T},
    ooff::Int,
    m::Int,
    p_off::Int,
    nrows::Int,
    pos_first::Int,
    len::Int,
    uoff::Int,
    md::Int,
    a::Int,
    b::Int,
    wd::Int,
    ddoff::Int,
) where {T}
    @inbounds for jj in 1:len
        pcol = pos_first + jj - 1
        db = ooff + (pcol - 1) * m - 1 + p_off - 1
        aj = a + jj - 1
        for k in 1:wd
            ub = uoff + (k - 1) * md - 1
            dk = _ngp_dw(ldl, dbuf, ddoff, wd, k)
            c = _ngp_conjw(ldl, obuf[ub + aj], dk)
            @simd for ii in 1:nrows
                obuf[db + ii] = muladd(-obuf[ub + b + ii], c, obuf[db + ii])
            end
        end
    end
    return nothing
end

function _ngp_off_update_scatter!(
    ldl::Val,
    dbuf::Vector{T},
    obuf::Vector{T},
    ooff::Int,
    m::Int,
    E,
    f::Int,
    Ed,
    a::Int,
    b::Int,
    uoff::Int,
    md::Int,
    wd::Int,
    ddoff::Int,
) where {T}
    @inbounds begin
        epos = searchsortedfirst(E, Ed[b + 1])
        for ii in (b + 1):md
            r = Ed[ii]
            while epos <= m && E[epos] < r
                epos += 1
            end
            (epos <= m && E[epos] == r) || continue
            p_i = epos
            for jj in a:b
                pcol = Ed[jj] - f + 1
                s = zero(T)
                for k in 1:wd
                    ub = uoff + (k - 1) * md
                    dk = _ngp_dw(ldl, dbuf, ddoff, wd, k)
                    s = muladd(obuf[ub + ii - 1], _ngp_conjw(ldl, obuf[ub + jj - 1], dk), s)
                end
                obuf[ooff + (pcol - 1) * m + p_i - 1] -= s
            end
        end
    end
    return nothing
end

function _ngpeyton_supernode!(
    j::Int,
    Ap::SparseMatrixCSC,
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    extrows,
    plan,
    dbuf,
    obuf,
    diagptr::Vector{Int},
    offptr::Vector{Int},
    check::Bool,
)
    T = eltype(Ap)
    f = firstcol[j]
    l = lastcol[j]
    E = extrows[j]
    m = length(E)
    w = l - f + 1
    doff = diagptr[j]
    ooff = offptr[j]
    ldl = Val(false)

    _mtl5_diag_lower_flat!(dbuf, doff, Ap, f, l, w)
    _mtl5_offdiag_block_flat!(obuf, ooff, Ap, E, f, l, m, w)

    pj = plan[j]
    @inbounds for q in 1:8:length(pj)
        d = pj[q]
        a = pj[q + 1]
        b = pj[q + 2]
        pos_first = pj[q + 3]
        len = pj[q + 4]
        p_off = pj[q + 5]
        p_end = pj[q + 6]
        flags = pj[q + 7]
        Ed = extrows[d]
        md = length(Ed)
        uoff = offptr[d]
        wd = lastcol[d] - firstcol[d] + 1
        ddoff = diagptr[d]
        cols_contig = (flags & 1) != 0

        if cols_contig
            if _use_host_blas(T) && len * len * wd >= _RANKK_HOST_MIN_WORK
                Dd = unsafe_wrap(Array, pointer(dbuf, doff), (w, w))
                Ud = unsafe_wrap(Array, pointer(obuf, uoff), (md, wd))
                GC.@preserve dbuf obuf Dd Ud begin
                    symm_rankk_update!(
                        view(
                            Dd,
                            pos_first:(pos_first + len - 1),
                            pos_first:(pos_first + len - 1),
                        ),
                        view(Ud, a:(a + len - 1), :),
                        -one(T),
                        one(T),
                    )
                end
            else
                _ngp_diag_update_contig!(
                    ldl, dbuf, doff, w, pos_first, len, obuf, uoff, md, a, wd, ddoff
                )
            end
        else
            _ngp_diag_update_scatter!(
                ldl, dbuf, doff, w, f, Ed, a, b, obuf, uoff, md, wd, ddoff
            )
        end

        p_off == 0 && continue
        rows_contig = (flags & 2) != 0
        if cols_contig && rows_contig
            nrows = p_end - p_off + 1
            if _use_host_blas(T) && nrows * len * wd >= _GEMM_NT_HOST_MIN_WORK
                Dd = unsafe_wrap(Array, pointer(dbuf, doff), (w, w))
                Doff = unsafe_wrap(Array, pointer(obuf, ooff), (m, w))
                Ud = unsafe_wrap(Array, pointer(obuf, uoff), (md, wd))
                GC.@preserve dbuf obuf Dd Doff Ud begin
                    gemm_conjtrans_update!(
                        view(Doff, p_off:p_end, pos_first:(pos_first + len - 1)),
                        view(Ud, (b + 1):(b + nrows), :),
                        view(Ud, a:(a + len - 1), :),
                        -one(T),
                        one(T),
                    )
                end
            else
                _ngp_off_update_contig!(
                    ldl,
                    dbuf,
                    obuf,
                    ooff,
                    m,
                    p_off,
                    nrows,
                    pos_first,
                    len,
                    uoff,
                    md,
                    a,
                    b,
                    wd,
                    ddoff,
                )
            end
        else
            _ngp_off_update_scatter!(
                ldl, dbuf, obuf, ooff, m, E, f, Ed, a, b, uoff, md, wd, ddoff
            )
        end
    end

    if _use_host_blas(T) && w >= _CHOL_HOST_MIN
        Dd = unsafe_wrap(Array, pointer(dbuf, doff), (w, w))
        GC.@preserve dbuf begin
            chol_lower!(Dd; check=check)
        end
    else
        _mtl5_chol_lower_flat!(dbuf, doff, w, check)
    end
    if m > 0
        if _offdiag_host_gate(T, m, w)
            Dd = unsafe_wrap(Array, pointer(dbuf, doff), (w, w))
            Doff = unsafe_wrap(Array, pointer(obuf, ooff), (m, w))
            GC.@preserve dbuf obuf begin
                offdiag_solve!(Doff, Dd)
            end
        else
            _mtl5_offdiag_solve_flat!(obuf, ooff, dbuf, doff, m, w)
        end
    end
    return nothing
end

function _ngpeyton_ldlt_supernode!(
    j::Int,
    Ap::SparseMatrixCSC,
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    extrows,
    plan,
    dbuf,
    obuf,
    diagptr::Vector{Int},
    offptr::Vector{Int},
    dwork::Vector,
    work::Matrix,
)
    T = eltype(Ap)
    f = firstcol[j]
    l = lastcol[j]
    E = extrows[j]
    m = length(E)
    w = l - f + 1
    doff = diagptr[j]
    ooff = offptr[j]
    ldl = Val(true)

    _mtl5_diag_lower_flat!(dbuf, doff, Ap, f, l, w)
    _mtl5_offdiag_block_flat!(obuf, ooff, Ap, E, f, l, m, w)

    pj = plan[j]
    @inbounds for q in 1:8:length(pj)
        d = pj[q]
        a = pj[q + 1]
        b = pj[q + 2]
        pos_first = pj[q + 3]
        len = pj[q + 4]
        p_off = pj[q + 5]
        p_end = pj[q + 6]
        flags = pj[q + 7]
        Ed = extrows[d]
        md = length(Ed)
        uoff = offptr[d]
        wd = lastcol[d] - firstcol[d] + 1
        ddoff = diagptr[d]
        cols_contig = (flags & 1) != 0

        if cols_contig
            if _use_host_blas(T) && len * wd >= 1024
                for k in 1:wd
                    dwork[k] = real(dbuf[ddoff + (k - 1) * (wd + 1)])
                end
                Dd = unsafe_wrap(Array, pointer(dbuf, doff), (w, w))
                Ud = unsafe_wrap(Array, pointer(obuf, uoff), (md, wd))
                dview = view(dwork, 1:wd)
                GC.@preserve dbuf obuf dwork Dd Ud dview begin
                    rankk_d_update!(
                        view(
                            Dd,
                            pos_first:(pos_first + len - 1),
                            pos_first:(pos_first + len - 1),
                        ),
                        view(Ud, a:(a + len - 1), :),
                        dview,
                        -one(T),
                        one(T);
                        work=work,
                    )
                end
            else
                _ngp_diag_update_contig!(
                    ldl, dbuf, doff, w, pos_first, len, obuf, uoff, md, a, wd, ddoff
                )
            end
        else
            _ngp_diag_update_scatter!(
                ldl, dbuf, doff, w, f, Ed, a, b, obuf, uoff, md, wd, ddoff
            )
        end

        p_off == 0 && continue
        rows_contig = (flags & 2) != 0
        if cols_contig && rows_contig
            nrows = p_end - p_off + 1
            if _use_host_blas(T) && nrows * wd >= 1024
                for k in 1:wd
                    dwork[k] = real(dbuf[ddoff + (k - 1) * (wd + 1)])
                end
                Doff = unsafe_wrap(Array, pointer(obuf, ooff), (m, w))
                Ud = unsafe_wrap(Array, pointer(obuf, uoff), (md, wd))
                dview = view(dwork, 1:wd)
                GC.@preserve dbuf obuf dwork Doff Ud dview begin
                    gemm_weighted_conjtrans_update!(
                        view(Doff, p_off:p_end, pos_first:(pos_first + len - 1)),
                        view(Ud, (b + 1):(b + nrows), :),
                        view(Ud, a:(a + len - 1), :),
                        dview,
                        -one(T),
                        one(T);
                        work=work,
                    )
                end
            else
                _ngp_off_update_contig!(
                    ldl,
                    dbuf,
                    obuf,
                    ooff,
                    m,
                    p_off,
                    nrows,
                    pos_first,
                    len,
                    uoff,
                    md,
                    a,
                    b,
                    wd,
                    ddoff,
                )
            end
        else
            _ngp_off_update_scatter!(
                ldl, dbuf, obuf, ooff, m, E, f, Ed, a, b, uoff, md, wd, ddoff
            )
        end
    end

    if _use_host_blas(T) && w >= _CHOL_HOST_MIN
        Dd = unsafe_wrap(Array, pointer(dbuf, doff), (w, w))
        GC.@preserve dbuf begin
            ldl_lower!(Dd)
        end
    else
        _mtl5_ldl_lower_flat!(dbuf, doff, w)
    end
    if m > 0
        if _offdiag_host_gate(T, m, w)
            Dd = unsafe_wrap(Array, pointer(dbuf, doff), (w, w))
            Doff = unsafe_wrap(Array, pointer(obuf, ooff), (m, w))
            GC.@preserve dbuf obuf begin
                offdiag_solve_ldl!(Doff, Dd)
            end
        else
            _mtl5_offdiag_solve_ldl_flat!(obuf, ooff, dbuf, doff, m, w)
        end
    end
    return nothing
end

_ngpeyton_factor_type(::CholStyle) = NgPeytonFactor
_ngpeyton_factor_type(::LdltStyle) = LdltFactor
