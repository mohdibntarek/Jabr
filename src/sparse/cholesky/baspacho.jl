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

function _baspacho_parallel_levels!(
    style::AbstractFactorStyle,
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
    level_buckets,
)
    nt = Threads.nthreads()
    bufs = if isbitstype(eltype(Ap))
        [_SparseScratchArena(Vector{Vector{UInt8}}(), 0, 0) for _ in 1:nt]
    else
        nothing
    end
    for lev in 1:length(level_buckets)
        buckets = level_buckets[lev]
        if length(buckets) > 1
            _parfor_chunks(length(buckets), true) do t, lo, hi
                local j, buf
                buf = bufs === nothing ? nothing : bufs[t]
                @inbounds for idx in lo:hi
                    j = buckets[idx]
                    _baspacho_supernode!(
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
                        true,
                        buf,
                    )
                end
            end
        else
            @inbounds for idx in 1:length(buckets)
                j = buckets[idx]
                buf = bufs === nothing ? nothing : bufs[1]
                _baspacho_supernode!(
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
                    true,
                    buf,
                )
            end
        end
    end
    return nothing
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

    setup = children_setup(sym)
    firstcol = setup.firstcol
    lastcol = setup.lastcol
    extrows = setup.extrows
    childrensuper = setup.childrensuper
    level_buckets = setup.level_buckets
    cextpos = _baspacho_extpos_cached(setup, sym)
    ns = length(firstcol)

    dbuf, obuf, diagptr, offptr = _supernodal_buffers(firstcol, lastcol, extrows, T)
    contrib = Vector{_contrib_eltype(T)}(nothing, ns)
    use_threads = _mf_thread_gate(setup, enabled, style isa CholStyle)
    is_ldlt = style isa LdltStyle
    ser_ldlt = is_ldlt && !use_threads
    maxm = 0
    maxw = 0
    if ser_ldlt
        @inbounds for j in 1:ns
            mj = length(extrows[j])
            mj > maxm && (maxm = mj)
            wj = lastcol[j] - firstcol[j] + 1
            wj > maxw && (maxw = wj)
        end
    end
    dwork = ser_ldlt ? Vector{T}(undef, maxw) : T[]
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

    if use_threads
        _with_blas(
            () -> _baspacho_parallel_levels!(
                style,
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
                level_buckets,
            ),
            _super_blas_single(blas),
        )
    else
        _level_loop =
            () -> begin
                for lev in 1:length(level_buckets)
                    _parfor(level_buckets[lev], false) do j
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
                            true,
                            nothing,
                            dwork,
                            work,
                        )
                    end
                end
            end

        # No `try/finally` (it would block Mooncake from compiling a rule through the
        # factorization, see `_with_single_blas`): the Bumper scratch is released on
        # the normal path. An unexpected exception leaves the task-local buffer
        # un-reset; the next factorization call reuses and resets it.
        GC.@preserve workbuf work begin
            _with_blas(_level_loop, _super_blas_single(blas))
        end
        _release_bump_buffer!()
    end
    ser_ldlt && _release_scratch!(T, :chol_work, workbuf)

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
    bump_buf=nothing,
    dwork=nothing,
    work=nothing,
)
    T = eltype(Ap)
    f = firstcol[j]
    l = lastcol[j]
    E = extrows[j]
    m = length(E)
    w = l - f + 1
    doff = diagptr[j]
    ooff = offptr[j]

    _mtl5_diag_lower_flat!(dbuf, doff, Ap, f, l, w)
    _mtl5_offdiag_block_flat!(obuf, ooff, Ap, E, f, l, m, w)
    Cb = if m == 0
        Matrix{T}(undef, 0, 0)
    else
        (
            if use_bumper
                (
                    if bump_buf === nothing
                        _bump_matrix_strided!(T, m, m)
                    else
                        _bump_matrix_strided!(bump_buf, T, m, m)
                    end
                )
            else
                fill!(Matrix{T}(undef, m, m), zero(T))
            end
        )
    end

    @inbounds for c in childrensuper[j]
        Cc = contrib[c]
        Cc === nothing && continue
        Ec = extrows[c]
        mc = length(Ec)
        ep = cextpos[c]
        ne = length(ep)
        b = mc - ne
        # Fast paths when the child's internal rows are the full parent block
        # and its trailing external rows occupy a contiguous prefix of the
        # parent's external rows (the common multifrontal extend-add case).
        int_contig = b > 0 && b == w && Ec[1] == f && Ec[b] == l
        ext_contig = ne > 0 && ep[1] == 1 && ep[ne] == ne

        if int_contig
            # internal↔internal -> Dd (contiguous b×b block)
            for jj in 1:b
                db = doff + (jj - 1) * w
                @simd for ii in 1:b
                    dbuf[db + ii - 1] += Cc[ii, jj]
                end
            end
        else
            for jj in 1:b
                cj = Ec[jj] - f + 1
                db = doff + (cj - 1) * w
                for ii in 1:b
                    dbuf[db + (Ec[ii] - f + 1) - 1] += Cc[ii, jj]
                end
            end
        end
        if b > 0 && ne > 0
            if int_contig && ext_contig
                for jj in 1:b
                    db = ooff + (jj - 1) * m
                    @simd for ii in 1:ne
                        obuf[db + ii - 1] += Cc[b + ii, jj]
                    end
                end
            else
                for jj in 1:b
                    cj = Ec[jj] - f + 1
                    db = ooff + (cj - 1) * m
                    for ii in 1:ne
                        obuf[db + ep[ii] - 1] += Cc[b + ii, jj]
                    end
                end
            end
        end
        if ne > 0
            if ext_contig
                for jj in 1:ne
                    @simd for ii in 1:ne
                        Cb[ii, jj] += Cc[b + ii, b + jj]
                    end
                end
            else
                for jj in 1:ne
                    cj = ep[jj]
                    for ii in 1:ne
                        Cb[ep[ii], cj] += Cc[b + ii, b + jj]
                    end
                end
            end
        end
    end

    _baspacho_numeric!(
        style, dbuf, doff, obuf, ooff, Cb, T, m, w, check, j, contrib, dwork, work
    )
    return nothing
end

# Schur complement Cb -= Loff · (D) · Loffᴴ with Loff stored flat (m×w).
@inline function _baspacho_schur!(
    ldl::Val,
    Cb::Matrix{T},
    dbuf::Vector{T},
    doff::Int,
    obuf::Vector{T},
    ooff::Int,
    m::Int,
    w::Int,
) where {T}
    if ldl === Val(false) && _use_host_blas(T) && m * m * w >= _GEMM_NT_HOST_MIN_WORK
        Doff = unsafe_wrap(Array, pointer(obuf, ooff), (m, w))
        GC.@preserve obuf Doff Cb begin
            gemm_conjtrans_update!(Cb, Doff, Doff, -one(T), one(T))
        end
        return Cb
    end
    @inbounds for jj in 1:m
        for k in 1:w
            ub = ooff + (k - 1) * m - 1
            dk = _ngp_dw(ldl, dbuf, doff, w, k)
            c = _ngp_conjw(ldl, obuf[ub + jj], dk)
            @simd for ii in 1:m
                Cb[ii, jj] = muladd(-obuf[ub + ii], c, Cb[ii, jj])
            end
        end
    end
    return Cb
end

# Cholesky numeric tail: factor Dd = Ld·Ld', solve Loff, and form the Schur
# complement F_EE - Loff·Loffᴴ.
function _baspacho_numeric!(
    ::CholStyle, dbuf, doff, obuf, ooff, Cb, T, m, w, check, j, contrib, dwork, work
)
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
        _baspacho_schur!(Val(false), Cb, dbuf, doff, obuf, ooff, m, w)
        contrib[j] = Cb
    end
    return nothing
end

# LDLᵀ numeric tail: factor Dd = Ld·diag(D)·Ld', solve Loff, and form the Schur
# complement F_EE - Loff·diag(D)·Loffᴴ.
function _baspacho_numeric!(
    ::LdltStyle, dbuf, doff, obuf, ooff, Cb, T, m, w, check, j, contrib, dwork, work
)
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
        if _use_host_blas(T) &&
            m * w >= 1024 &&
            dwork !== nothing &&
            work !== nothing &&
            size(work, 1) >= m &&
            size(work, 2) >= w
            dw = dwork::Vector{T}
            @inbounds for k in 1:w
                dw[k] = real(dbuf[doff + (k - 1) * (w + 1)])
            end
            Doff = unsafe_wrap(Array, pointer(obuf, ooff), (m, w))
            dview = view(dw, 1:w)
            GC.@preserve dbuf obuf dw work Doff dview begin
                gemm_weighted_conjtrans_update!(
                    Cb, Doff, Doff, dview, -one(T), one(T); work=work
                )
            end
        else
            _baspacho_schur!(Val(true), Cb, dbuf, doff, obuf, ooff, m, w)
        end
        contrib[j] = Cb
    end
    return nothing
end

_baspacho_factor_type(::CholStyle) = BaspachoFactor
_baspacho_factor_type(::LdltStyle) = LdltFactor
