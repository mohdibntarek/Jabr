# Shared solve routines and the public solve interface.

# Packed dense-triangle index helpers (shared by dense-backed factor solves).
@inline _dense_lower_pos(m::Int, i::Int, j::Int) =
    ((j - 1) * (2m - j + 2)) ÷ 2 + (i - j) + 1
@inline _dense_upper_pos(i::Int, j::Int) = ((j - 1) * j) ÷ 2 + i

# Host BLAS triangular solves (trsv) on dense supernode diagonal blocks.
# Blocks are stored as full w×w column-major matrices in the flat factor
# buffers, so only the lower triangle is referenced; above this width BLAS
# beats the scalar/SIMD AXPY loop (native solve kernels use BLAS/SIMD for large
# fronts as well).
const _SOLVE_BLAS_MIN_W = 32
@inline _solve_blas_w(::Type{T}, w::Int) where {T} = false

# Contiguous vector kernels for packed supernodal solves. These mirror the
# native `solveAxpySub`/`solveDot` FMA loops (4 independent vector lanes on
# x86-64); explicit `muladd` lets LLVM contract multiply+add into FMA.
@inline function _solve_axpy_sub!(
    dst::AbstractVector, doff::Int, src::Vector{TF}, soff::Int, alpha, len::Int
) where {TF}
    @inbounds begin
        if len >= 4
            @simd for t in 1:len
                i = doff + t - 1
                dst[i] = muladd(-src[soff + t - 1], alpha, dst[i])
            end
        else
            for t in 1:len
                i = doff + t - 1
                dst[i] = muladd(-src[soff + t - 1], alpha, dst[i])
            end
        end
    end
    return nothing
end

# Dot product with the first operand conjugated (gather form of Lᴴ solves).
@inline function _solve_dot(
    a::AbstractVector, ao::Int, b::AbstractVector, bo::Int, len::Int
)
    T = eltype(b)
    @inbounds begin
        s0 = zero(T)
        s1 = zero(T)
        s2 = zero(T)
        s3 = zero(T)
        t = 0
        while t + 4 <= len
            s0 = muladd(conj(a[ao + t]), b[bo + t], s0)
            s1 = muladd(conj(a[ao + t + 1]), b[bo + t + 1], s1)
            s2 = muladd(conj(a[ao + t + 2]), b[bo + t + 2], s2)
            s3 = muladd(conj(a[ao + t + 3]), b[bo + t + 3], s3)
            t += 4
        end
        while t < len
            s0 = muladd(conj(a[ao + t]), b[bo + t], s0)
            t += 1
        end
        return (s0 + s1) + (s2 + s3)
    end
end

@inline function _solve_scatter_axpy!(
    xp::AbstractVector,
    edata::Vector{Int},
    e0::Int,
    offdiag::Vector{TF},
    oo::Int,
    m::Int,
    alpha,
) where {TF}
    @inbounds begin
        t = 0
        while t + 4 <= m
            r0 = edata[e0 + t]
            r1 = edata[e0 + t + 1]
            r2 = edata[e0 + t + 2]
            r3 = edata[e0 + t + 3]
            xp[r0] = muladd(-offdiag[oo + t], alpha, xp[r0])
            xp[r1] = muladd(-offdiag[oo + t + 1], alpha, xp[r1])
            xp[r2] = muladd(-offdiag[oo + t + 2], alpha, xp[r2])
            xp[r3] = muladd(-offdiag[oo + t + 3], alpha, xp[r3])
            t += 4
        end
        while t < m
            r = edata[e0 + t]
            xp[r] = muladd(-offdiag[oo + t], alpha, xp[r])
            t += 1
        end
    end
    return nothing
end

@inline function _solve_scatter_dot(
    xp::AbstractVector, edata::Vector{Int}, e0::Int, offdiag::Vector{TF}, oo::Int, m::Int
) where {TF}
    T = eltype(xp)
    @inbounds begin
        s0 = zero(T)
        s1 = zero(T)
        s2 = zero(T)
        s3 = zero(T)
        t = 0
        while t + 4 <= m
            s0 = muladd(conj(offdiag[oo + t]), xp[edata[e0 + t]], s0)
            s1 = muladd(conj(offdiag[oo + t + 1]), xp[edata[e0 + t + 1]], s1)
            s2 = muladd(conj(offdiag[oo + t + 2]), xp[edata[e0 + t + 2]], s2)
            s3 = muladd(conj(offdiag[oo + t + 3]), xp[edata[e0 + t + 3]], s3)
            t += 4
        end
        while t < m
            s0 = muladd(conj(offdiag[oo + t]), xp[edata[e0 + t]], s0)
            t += 1
        end
        return (s0 + s1) + (s2 + s3)
    end
end

# Helper for a diagonal triangular solve on a dense block whose full w×w
# column-major storage starts at `do_` in `diag`.
@inline function _solve_dense_fwd!(
    diag::Vector{TF}, do_::Int, xp::AbstractVector, f::Int, w::Int
) where {TF}
    if w == 1
        @inbounds xp[f] /= diag[do_]
    elseif w == 3
        @inbounds begin
            d = do_
            x0 = xp[f] / diag[d]
            x1 = muladd(-diag[d + 1], x0, xp[f + 1])
            x2 = muladd(-diag[d + 2], x0, xp[f + 2])
            x1 /= diag[d + 4]
            x2 = muladd(-diag[d + 5], x1, x2)
            x2 /= diag[d + 8]
            xp[f] = x0
            xp[f + 1] = x1
            xp[f + 2] = x2
        end
    else
        @inbounds for k in 1:w
            jb = do_ + (k - 1) * w
            xk = xp[f + k - 1] / diag[jb + k - 1]
            xp[f + k - 1] = xk
            if k < w
                _solve_axpy_sub!(xp, f + k, diag, jb + k, xk, w - k)
            end
        end
    end
    return nothing
end

@inline function _solve_dense_bwd!(
    diag::Vector{TF}, do_::Int, xp::AbstractVector, f::Int, w::Int
) where {TF}
    if w == 1
        @inbounds xp[f] /= conj(diag[do_])
    elseif w == 3
        @inbounds begin
            d = do_
            x2 = xp[f + 2] / conj(diag[d + 8])
            x1 = (xp[f + 1] - conj(diag[d + 5]) * x2) / conj(diag[d + 4])
            x0 = (xp[f] - (conj(diag[d + 1]) * x1 + conj(diag[d + 2]) * x2)) / conj(diag[d])
            xp[f] = x0
            xp[f + 1] = x1
            xp[f + 2] = x2
        end
    else
        @inbounds for k in w:-1:1
            jb = do_ + (k - 1) * w
            s = k < w ? _solve_dot(diag, jb + k, xp, f + k, w - k) : zero(eltype(xp))
            xp[f + k - 1] = (xp[f + k - 1] - s) / conj(diag[jb + k - 1])
        end
    end
    return nothing
end

@inline function _solve_offdiag_fwd_batched!(
    xp::AbstractVector,
    edata::Vector{Int},
    e0::Int,
    offdiag::Vector{TF},
    oo::Int,
    f::Int,
    w::Int,
    m::Int,
    buf::Vector,
) where {TF}
    @inbounds begin
        t = 0
        while t + 4 <= m
            buf[t + 1] = xp[edata[e0 + t]]
            buf[t + 2] = xp[edata[e0 + t + 1]]
            buf[t + 3] = xp[edata[e0 + t + 2]]
            buf[t + 4] = xp[edata[e0 + t + 3]]
            t += 4
        end
        while t < m
            buf[t + 1] = xp[edata[e0 + t]]
            t += 1
        end
        for kk in 1:w
            xk = xp[f + kk - 1]
            _solve_axpy_sub!(buf, 1, offdiag, oo + (kk - 1) * m, xk, m)
        end
        t = 0
        while t + 4 <= m
            xp[edata[e0 + t]] = buf[t + 1]
            xp[edata[e0 + t + 1]] = buf[t + 2]
            xp[edata[e0 + t + 2]] = buf[t + 3]
            xp[edata[e0 + t + 3]] = buf[t + 4]
            t += 4
        end
        while t < m
            xp[edata[e0 + t]] = buf[t + 1]
            t += 1
        end
    end
    return nothing
end

@inline function _solve_offdiag_bwd_batched!(
    xp::AbstractVector,
    edata::Vector{Int},
    e0::Int,
    offdiag::Vector{TF},
    oo::Int,
    f::Int,
    w::Int,
    m::Int,
    buf::Vector,
) where {TF}
    @inbounds begin
        t = 0
        while t + 4 <= m
            buf[t + 1] = xp[edata[e0 + t]]
            buf[t + 2] = xp[edata[e0 + t + 1]]
            buf[t + 3] = xp[edata[e0 + t + 2]]
            buf[t + 4] = xp[edata[e0 + t + 3]]
            t += 4
        end
        while t < m
            buf[t + 1] = xp[edata[e0 + t]]
            t += 1
        end
        for kk in 1:w
            s = _solve_dot(offdiag, oo + (kk - 1) * m, buf, 1, m)
            xp[f + kk - 1] -= s
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Supernodal triangular solves
# ---------------------------------------------------------------------------

function _solve_supernodal!(
    F::AbstractSupernodal{TF}, xp::AbstractVector{TX}, enabled::Bool
) where {TF,TX}
    firstcol = _firstcol(F)
    lastcol = _lastcol(F)
    extrows = _extrows(F)
    buf = _acquire_scratch(TX, :solve_offdiag, 1024)

    # The diagonal/off-diagonal blocks are stored flat (column-major), so the
    # triangular solves and scatter/gather are done directly on the flat buffers
    # with explicit indices — no per-supernode `reshape(view(...))`/`LowerTriangular`
    # wrappers, so a solve allocates nothing.

    # Forward solve: L y = xp (scatter form). A supernode's parent always owns a
    # strictly larger column range (parent index > child index), so supernode
    # index order *is* a topological order and no assembly-tree metadata needs
    # to be rebuilt. O(nnz(L)) work, no allocations. (Left serial: the scatter
    # writes ancestor rows, so two same-level supernodes would race.)
    try
        _fwd_supernodal!(F, xp, firstcol, lastcol, extrows, buf)

        # Backward solve: L' x = y (gather form; ancestors before descendants).
        # Serial: level-scheduling the backward solve was measured ~1.9× *slower*
        # than the serial gather at 8 threads (the level buckets are small, so the
        # per-level task spawn dominates; and the single-RHS solve is on the hot
        # path of every factorization use). The `enabled` flag only affects the
        # multi-RHS column loop (`ldiv!(F, B)`) below. See the threading benchmark in
        # the commit history.
        _bwd_supernodal!(F, xp, firstcol, lastcol, extrows, buf)
    finally
        _release_scratch!(TX, :solve_offdiag, buf)
    end

    return xp
end

function _fwd_supernodal!(
    F::AbstractSupernodal{TF},
    xp::AbstractVector{TX},
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    extrows::PackedRows{Vector{Int}},
    buf::Vector,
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
        _solve_dense_fwd!(diag, do_, xp, f, w)
        # scatter Loff·y onto ancestor rows
        m = eptr[j + 1] - eptr[j]
        m == 0 && continue
        oo = offptr[j]
        e0 = eptr[j]
        contig = edata[e0 + m - 1] - edata[e0] == m - 1
        if contig
            r0 = edata[e0]
            for k in 1:w
                _solve_axpy_sub!(xp, r0, offdiag, oo + (k - 1) * m, xp[f + k - 1], m)
            end
        elseif w == 1
            _solve_scatter_axpy!(xp, edata, e0, offdiag, oo, m, xp[f])
        elseif w == 3
            if m >= 8 && m <= 1024
                _solve_offdiag_fwd_batched!(xp, edata, e0, offdiag, oo, f, 3, m, buf)
            else
                @inbounds begin
                    x0 = xp[f]
                    x1 = xp[f + 1]
                    x2 = xp[f + 2]
                    t = 0
                    while t + 4 <= m
                        r0 = edata[e0 + t]
                        r1 = edata[e0 + t + 1]
                        r2 = edata[e0 + t + 2]
                        r3 = edata[e0 + t + 3]
                        xp[r0] = muladd(
                            -offdiag[oo + t],
                            x0,
                            muladd(
                                -offdiag[oo + m + t],
                                x1,
                                muladd(-offdiag[oo + 2m + t], x2, xp[r0]),
                            ),
                        )
                        xp[r1] = muladd(
                            -offdiag[oo + t + 1],
                            x0,
                            muladd(
                                -offdiag[oo + m + t + 1],
                                x1,
                                muladd(-offdiag[oo + 2m + t + 1], x2, xp[r1]),
                            ),
                        )
                        xp[r2] = muladd(
                            -offdiag[oo + t + 2],
                            x0,
                            muladd(
                                -offdiag[oo + m + t + 2],
                                x1,
                                muladd(-offdiag[oo + 2m + t + 2], x2, xp[r2]),
                            ),
                        )
                        xp[r3] = muladd(
                            -offdiag[oo + t + 3],
                            x0,
                            muladd(
                                -offdiag[oo + m + t + 3],
                                x1,
                                muladd(-offdiag[oo + 2m + t + 3], x2, xp[r3]),
                            ),
                        )
                        t += 4
                    end
                    while t < m
                        r = edata[e0 + t]
                        xp[r] = muladd(
                            -offdiag[oo + t],
                            x0,
                            muladd(
                                -offdiag[oo + m + t],
                                x1,
                                muladd(-offdiag[oo + 2m + t], x2, xp[r]),
                            ),
                        )
                        t += 1
                    end
                end
            end
        elseif w >= 3 && m >= 8 && m <= 1024
            _solve_offdiag_fwd_batched!(xp, edata, e0, offdiag, oo, f, w, m, buf)
        else
            for k in 1:w
                _solve_scatter_axpy!(
                    xp, edata, e0, offdiag, oo + (k - 1) * m, m, xp[f + k - 1]
                )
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
    buf::Vector,
) where {TF,TX}
    ns = length(firstcol)
    @inbounds for j in ns:-1:1
        _bwd_supernode!(F, xp, firstcol, lastcol, extrows, j, buf)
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
    buf::Vector,
) where {TF,TX}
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
        contig = edata[e0 + m - 1] - edata[e0] == m - 1
        if contig
            r0 = edata[e0]
            for k in 1:w
                s = _solve_dot(offdiag, oo + (k - 1) * m, xp, r0, m)
                @inbounds xp[f + k - 1] -= s
            end
        elseif w == 1
            s = _solve_scatter_dot(xp, edata, e0, offdiag, oo, m)
            @inbounds xp[f] -= s
        elseif w == 3
            if m >= 8 && m <= 1024
                _solve_offdiag_bwd_batched!(xp, edata, e0, offdiag, oo, f, 3, m, buf)
            else
                @inbounds begin
                    s0 = zero(TX)
                    s0b = zero(TX)
                    s0c = zero(TX)
                    s0d = zero(TX)
                    s1 = zero(TX)
                    s1b = zero(TX)
                    s1c = zero(TX)
                    s1d = zero(TX)
                    s2 = zero(TX)
                    s2b = zero(TX)
                    s2c = zero(TX)
                    s2d = zero(TX)
                    t = 0
                    while t + 4 <= m
                        v0 = xp[edata[e0 + t]]
                        v1 = xp[edata[e0 + t + 1]]
                        v2 = xp[edata[e0 + t + 2]]
                        v3 = xp[edata[e0 + t + 3]]
                        s0 = muladd(conj(offdiag[oo + t]), v0, s0)
                        s1 = muladd(conj(offdiag[oo + m + t]), v0, s1)
                        s2 = muladd(conj(offdiag[oo + 2m + t]), v0, s2)
                        s0b = muladd(conj(offdiag[oo + t + 1]), v1, s0b)
                        s1b = muladd(conj(offdiag[oo + m + t + 1]), v1, s1b)
                        s2b = muladd(conj(offdiag[oo + 2m + t + 1]), v1, s2b)
                        s0c = muladd(conj(offdiag[oo + t + 2]), v2, s0c)
                        s1c = muladd(conj(offdiag[oo + m + t + 2]), v2, s1c)
                        s2c = muladd(conj(offdiag[oo + 2m + t + 2]), v2, s2c)
                        s0d = muladd(conj(offdiag[oo + t + 3]), v3, s0d)
                        s1d = muladd(conj(offdiag[oo + m + t + 3]), v3, s1d)
                        s2d = muladd(conj(offdiag[oo + 2m + t + 3]), v3, s2d)
                        t += 4
                    end
                    while t < m
                        v0 = xp[edata[e0 + t]]
                        s0 = muladd(conj(offdiag[oo + t]), v0, s0)
                        s1 = muladd(conj(offdiag[oo + m + t]), v0, s1)
                        s2 = muladd(conj(offdiag[oo + 2m + t]), v0, s2)
                        t += 1
                    end
                    xp[f] -= (s0 + s0b) + (s0c + s0d)
                    xp[f + 1] -= (s1 + s1b) + (s1c + s1d)
                    xp[f + 2] -= (s2 + s2b) + (s2c + s2d)
                end
            end
        elseif w >= 2 && m >= 8 && m <= 1024
            _solve_offdiag_bwd_batched!(xp, edata, e0, offdiag, oo, f, w, m, buf)
        else
            for k in 1:w
                s = _solve_scatter_dot(xp, edata, e0, offdiag, oo + (k - 1) * m, m)
                @inbounds xp[f + k - 1] -= s
            end
        end
    end
    do_ = diagptr[j]
    # dense backward solve Ldᴴ·x = xp[f:f+w-1]
    _solve_dense_bwd!(diag, do_, xp, f, w)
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
                jb = ((j - 1) * (2n - j + 2)) >> 1
                dj = nz[jb + 1]
                iszero(dj) && throw(SingularException(j))
                yj = bp[j] / dj
                bp[j] = yj
                len = n - j
                @simd for t in 1:len
                    bp[j + t] -= nz[jb + t + 1] * yj
                end
            end
            @inbounds for j in n:-1:1
                jb = ((j - 1) * (2n - j + 2)) >> 1
                s = zero(T)
                len = n - j
                @simd for t in 1:len
                    s += conj(nz[jb + t + 1]) * bp[j + t]
                end
                dj = nz[jb + 1]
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
        yj = bp[j] / dj
        bp[j] = yj
        p0 = Lp[j] + 1
        p1 = Lp[j + 1] - 1
        p = p0
        while p + 3 <= p1
            r0 = Li[p]
            r1 = Li[p + 1]
            r2 = Li[p + 2]
            r3 = Li[p + 3]
            bp[r0] = muladd(-Lx[p], yj, bp[r0])
            bp[r1] = muladd(-Lx[p + 1], yj, bp[r1])
            bp[r2] = muladd(-Lx[p + 2], yj, bp[r2])
            bp[r3] = muladd(-Lx[p + 3], yj, bp[r3])
            p += 4
        end
        while p <= p1
            r = Li[p]
            bp[r] = muladd(-Lx[p], yj, bp[r])
            p += 1
        end
    end

    T = eltype(bp)
    @inbounds for j in n:-1:1
        dj = Lx[Lp[j]]
        s0 = zero(T)
        s1 = zero(T)
        s2 = zero(T)
        s3 = zero(T)
        p = Lp[j] + 1
        p1 = Lp[j + 1] - 1
        while p + 3 <= p1
            s0 = muladd(conj(Lx[p]), bp[Li[p]], s0)
            s1 = muladd(conj(Lx[p + 1]), bp[Li[p + 1]], s1)
            s2 = muladd(conj(Lx[p + 2]), bp[Li[p + 2]], s2)
            s3 = muladd(conj(Lx[p + 3]), bp[Li[p + 3]], s3)
            p += 4
        end
        while p <= p1
            s0 = muladd(conj(Lx[p]), bp[Li[p]], s0)
            p += 1
        end
        s = (s0 + s1) + (s2 + s3)
        bp[j] = (bp[j] - s) / dj
    end

    return bp
end

# ---------------------------------------------------------------------------
# Public solve interface
# ---------------------------------------------------------------------------

# Every solve entry point gathers the RHS with `@inbounds`, so the row count
# must be validated first.
# The solves index the right-hand side with 1-based indices under `@inbounds`:
# offset axes are rejected (as `LinearAlgebra`'s `require_one_based_indexing`).
@inline function _check_rhs_rows(n::Int, b::AbstractVecOrMat)
    Base.require_one_based_indexing(b)
    size(b, 1) == n || throw(DimensionMismatch("RHS has $(size(b, 1)) rows; expected $n"))
    return nothing
end

function ldiv!(F::SimplicialFactor, b::AbstractVector; parallel=:auto)
    _resolve_serial(parallel, "the sparse solve")
    p = F.p
    _check_rhs_rows(length(p), b)
    bp = _acquire_scratch(eltype(b), :solve_bp, length(p))
    @inbounds for k in 1:length(p)
        bp[k] = b[p[k]]
    end
    _solve_simplicial!(F.L, bp)
    @inbounds for k in 1:length(p)
        b[p[k]] = bp[k]
    end
    _release_scratch!(eltype(b), :solve_bp, bp)
    return b
end

function Base.:\(F::SimplicialFactor{TF}, b::Vector{TB}; parallel=:auto) where {TF,TB}
    _resolve_serial(parallel, "the sparse solve")
    T2 = promote_type(TF, TB)
    p = F.p
    n = length(p)
    _check_rhs_rows(n, b)
    x = Vector{T2}(undef, n)
    bp = _acquire_scratch(T2, :solve_bp, n)
    try
        @inbounds for k in 1:n
            bp[k] = b[p[k]]
        end
        _solve_simplicial!(F.L, bp)
        @inbounds for k in 1:n
            x[p[k]] = bp[k]
        end
    finally
        _release_scratch!(T2, :solve_bp, bp)
    end
    return x
end

function ldiv!(
    F::AbstractSupernodal{TF}, b::AbstractVector{TB}; parallel=:auto
) where {TF,TB}
    enabled = _resolve_serial(parallel, "the sparse solve")
    p = _p(F)
    _check_rhs_rows(length(p), b)
    bp = _acquire_scratch(TB, :solve_bp, length(p))
    @inbounds for k in 1:length(p)
        bp[k] = b[p[k]]
    end
    _solve_supernodal!(F, bp, enabled)
    @inbounds for k in 1:length(p)
        b[p[k]] = bp[k]
    end
    _release_scratch!(TB, :solve_bp, bp)
    return b
end

function Base.:\(F::AbstractSupernodal{TF}, b::Vector{TB}; parallel=:auto) where {TF,TB}
    enabled = _resolve_serial(parallel, "the sparse solve")
    T2 = promote_type(TF, TB)
    p = _p(F)
    n = length(p)
    _check_rhs_rows(n, b)
    x = Vector{T2}(undef, n)
    bp = _acquire_scratch(T2, :solve_bp, n)
    try
        @inbounds for k in 1:n
            bp[k] = b[p[k]]
        end
        _solve_supernodal!(F, bp, enabled)
        @inbounds for k in 1:n
            x[p[k]] = bp[k]
        end
    finally
        _release_scratch!(T2, :solve_bp, bp)
    end
    return x
end

function ldiv!(F::AbstractNativeLinearAlgebra, B::AbstractMatrix; parallel=:auto)
    _check_rhs_rows(size(F, 1), B)
    enabled = _resolve_parallel(parallel)
    _parfor(1:size(B, 2), enabled) do c
        return _ldiv_col!(F, view(B, :, c), enabled)
    end
    return B
end

_ldiv_col!(F::SimplicialFactor, b, enabled) = ldiv!(F, b)

function _ldiv_col!(F::AbstractSupernodal, b, enabled)
    p = _p(F)
    bp = _acquire_scratch(eltype(b), :solve_bp, length(p))
    @inbounds for k in 1:length(p)
        bp[k] = b[p[k]]
    end
    _solve_supernodal!(F, bp, enabled)
    @inbounds for k in 1:length(p)
        b[p[k]] = bp[k]
    end
    _release_scratch!(eltype(b), :solve_bp, bp)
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
    if T2 === eltype(b) && b isa StridedArray
        return copy(b)
    end
    return T2.(b)
end

# `ldiv!` for the factors whose solve allocates its result (sparse QR/LQ): as
# the dense `ldiv!(F::AbstractDenseFactorization, B)` and LinearAlgebra, the
# solution `X` overwrites `B` (a tall least-squares solution fills its leading
# rows) and `B` is returned; a solution longer than `B` (the minimum-norm
# solution of a wide system) cannot fit and throws.
function _ldiv_into!(B::AbstractVecOrMat, X::AbstractVecOrMat)
    size(X, 1) <= size(B, 1) && size(X, 2) == size(B, 2) || throw(
        DimensionMismatch(
            "ldiv!: solution has size $(size(X)) but B has size $(size(B)); use F \\ B or solve!(X, F, B)",
        ),
    )
    if size(X) == size(B)
        copyto!(B, X)
    elseif B isa AbstractVector
        copyto!(B, 1, X, 1, length(X))
    else
        copyto!(view(B, 1:size(X, 1), :), X)
    end
    return B
end

function Base.:\(F::AbstractNativeLinearAlgebra, b::AbstractVecOrMat; parallel=:auto)
    x = _promote_rhs(F, b)
    ldiv!(F, x; parallel=parallel)
    return x
end

# ---------------------------------------------------------------------------
# Factorization inspection
# ---------------------------------------------------------------------------

# Run the checked factorization `f()` for `check = false`: a failure of type `E`
# (the `check = true` exception) returns a `FailedSparseFactor` instead.
function _unchecked(f, ::Type{E}, n::Int, ::Type{T}) where {E,T}
    return try
        f()
    catch err
        err isa E || rethrow()
        FailedSparseFactor{T}(n, err)
    end
end

Base.size(F::FailedSparseFactor) = (getfield(F, :n), getfield(F, :n))
function Base.size(F::FailedSparseFactor, d::Integer)
    return d == 1 || d == 2 ? getfield(F, :n) : 1
end
Base.eltype(::Type{<:FailedSparseFactor{T}}) where {T} = T
_fail(F::FailedSparseFactor) = throw(getfield(F, :exception))
function Base.getproperty(F::FailedSparseFactor, s::Symbol)
    s === :info && return getfield(F, :exception).info
    (s === :n || s === :exception) && return getfield(F, s)
    return _fail(F)
end
Base.propertynames(::FailedSparseFactor, private::Bool=false) = (:info, :exception, :n)
Base.adjoint(F::FailedSparseFactor) = F
Base.transpose(F::FailedSparseFactor) = F
ldiv!(F::FailedSparseFactor, B::AbstractVecOrMat; kwargs...) = _fail(F)
Base.:\(F::FailedSparseFactor, B::AbstractVecOrMat; kwargs...) = _fail(F)
function solve!(x::AbstractVecOrMat, F::FailedSparseFactor, b::AbstractVecOrMat; kwargs...)
    return _fail(F)
end
solve!(F::FailedSparseFactor, b::AbstractVecOrMat; kwargs...) = _fail(F)
Base.Matrix(F::FailedSparseFactor) = _fail(F)
for f in
    (:det, :logdet, :logabsdet, :rank, :perm, :colperm, :factor_nnz, :inertia, :condition)
    @eval $f(F::FailedSparseFactor) = _fail(F)
end

# `Matrix(F)` reconstructs the factored matrix `A` (as `LinearAlgebra` and the
# dense Jabr factors), undoing permutations and scalings; the factors themselves
# are the properties (`F.L`, `F.U`, `F.D`, `F.p`, ...).

# Dense `A` from the symmetrically permuted `M = A[p, p]`.
function _unpermute_sym(M::Matrix, p::Vector{Int})
    ip = invperm(p)
    return M[ip, ip]
end

Base.Matrix(F::SimplicialFactor) = _unpermute_sym(Matrix(F.L * F.U), F.p)
Base.Matrix(F::AbstractSupernodal) = _unpermute_sym(Matrix(F.L * F.U), _p(F))

# Sparse lower-triangular factor of a packed supernodal factor: the Cholesky `L`
# (`unit = false`), or the unit-lower `L` of an LDLᵀ factor (whose diagonal
# blocks hold `D` on the diagonal, replaced by ones).
function _supernodal_sparse_L(F, unit::Bool)
    n = size(F, 1)
    T = eltype(F)
    firstcol = getfield(F, :firstcol)::Vector{Int}
    lastcol = getfield(F, :lastcol)::Vector{Int}
    extrows = getfield(F, :extrows)
    colptr = Vector{Int}(undef, n + 1)
    colptr[1] = 1
    @inbounds for j in eachindex(firstcol), jj in firstcol[j]:lastcol[j]
        colptr[jj + 1] = lastcol[j] - jj + 1 + length(extrows[j])
    end
    @inbounds for j in 1:n
        colptr[j + 1] += colptr[j]
    end
    rowval = Vector{Int}(undef, colptr[n + 1] - 1)
    nzval = Vector{T}(undef, colptr[n + 1] - 1)
    @inbounds for j in eachindex(firstcol)
        f = firstcol[j]
        l = lastcol[j]
        Dd = _diag_block(F, j)
        Doff = _offdiag_block(F, j)
        E = extrows[j]
        for jj in f:l
            pos = colptr[jj]
            for ii in jj:l
                rowval[pos] = ii
                nzval[pos] = unit && ii == jj ? one(T) : Dd[ii - f + 1, jj - f + 1]
                pos += 1
            end
            for (idx, r) in enumerate(E)
                rowval[pos] = r
                nzval[pos] = Doff[idx, jj - f + 1]
                pos += 1
            end
        end
    end
    return _csc_sort_rows!(n, n, colptr, rowval, nzval)
end

# Sparse diagonal matrix with diagonal `d` (explicit zeros kept).
function _sparse_diagonal(d::AbstractVector{T}) where {T}
    n = length(d)
    return SparseMatrixCSC(n, n, collect(1:(n + 1)), collect(1:n), collect(T, d))
end

# Stdlib-style properties of the supernodal Cholesky factors (as
# `SimplicialFactor`): `F.L`, `F.U = F.L'` and `F.p`, with
# `A[F.p, F.p] ≈ F.L * F.U`.
function Base.getproperty(F::AbstractSupernodal, s::Symbol)
    s === :L && return _supernodal_sparse_L(F, false)
    s === :U && return adjoint(_supernodal_sparse_L(F, false))
    return getfield(F, s)
end
function Base.propertynames(::AbstractSupernodal, private::Bool=false)
    return (
        :L,
        :U,
        :p,
        (
            if private
                (
                    :n,
                    :firstcol,
                    :lastcol,
                    :extrows,
                    :diag,
                    :offdiag,
                    :diagptr,
                    :offptr,
                    :ip,
                )
            else
                ()
            end
        )...,
    )
end

Base.size(F::AbstractSupernodal) = (getfield(F, :n), getfield(F, :n))
Base.size(F::AbstractSupernodal, d::Integer) = d == 1 || d == 2 ? getfield(F, :n) : 1
# Stdlib-style properties (as `LinearAlgebra.Cholesky` / CHOLMOD): `F.L`,
# `F.U = F.L'` and `F.p`, with `A[F.p, F.p] ≈ F.L * F.U`.
function Base.getproperty(F::SimplicialFactor, s::Symbol)
    s === :U && return adjoint(getfield(F, :L))
    return getfield(F, s)
end
function Base.propertynames(::SimplicialFactor, private::Bool=false)
    return (:L, :U, :p, (private ? (:ip, :colcount) : ())...)
end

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

# A LuFactor whose L/U are full triangular CSC columns (dense triangular
# pattern) or dense-backed packed triangles can use contiguous packed solves
# instead of generic sparse scatter loops. Mirrors the native
# `isDenseTriangular` fast path.
function _lu_is_dense_tri_csc(L::SparseMatrixCSC, U::SparseMatrixCSC, n::Int)
    L.dense && return false
    U.dense && return false
    Lp = L.colptr
    Up = U.colptr
    (length(Lp) == n + 1 && length(Up) == n + 1) || return false
    Li = L.rowval
    Ui = U.rowval
    @inbounds for j in 1:n
        Lp[j + 1] - Lp[j] == n - j + 1 || return false
        Up[j + 1] - Up[j] == j || return false
        Li[Lp[j]] == j || return false
        Li[Lp[j + 1] - 1] == n || return false
        Ui[Up[j]] == 1 || return false
        Ui[Up[j + 1] - 1] == j || return false
    end
    return true
end

function _lu_solve_triangular!(F::LuFactor{TF}, bp::AbstractVector) where {TF}
    n = size(F.L, 1)
    if F.L.dense &&
        F.L.triangular === :lower &&
        F.U.triangular === :upper &&
        F.L.m == n &&
        F.U.m == n &&
        F.U.n == n
        # Dense-backed packed lower/upper triangles.
        Lz = F.L.nzval
        Uz = F.U.nzval
        @inbounds for j in 1:n
            yj = bp[j]
            jb = ((j - 1) * (2n - j + 2)) >> 1
            len = n - j
            if len > 0
                @simd for t in 1:len
                    i = j + t
                    bp[i] = muladd(-Lz[jb + t + 1], yj, bp[i])
                end
            end
        end
        @inbounds for j in n:-1:1
            jb = ((j - 1) * j) >> 1
            diag = Uz[jb + j]
            iszero(diag) && throw(SingularException(j))
            xj = bp[j] / diag
            bp[j] = xj
            len = j - 1
            if len > 0
                @simd for i in 1:len
                    bp[i] = muladd(-Uz[jb + i], xj, bp[i])
                end
            end
        end
    elseif _lu_is_dense_tri_csc(F.L, F.U, n)
        # Ordinary CSC storage with dense triangular columns (e.g. the
        # symmetric-pattern / supernodal fronts on a dense pattern).
        Lp = F.L.colptr
        Lx = F.L.nzval
        Up = F.U.colptr
        Ux = F.U.nzval
        @inbounds for j in 1:n
            yj = bp[j]
            base = Lp[j] + 1
            len = n - j
            if len > 0
                @simd for t in 1:len
                    i = j + t
                    bp[i] = muladd(-Lx[base + t - 1], yj, bp[i])
                end
            end
        end
        @inbounds for j in n:-1:1
            qlast = Up[j + 1] - 1
            xj = bp[j] / Ux[qlast]
            bp[j] = xj
            base = Up[j]
            len = j - 1
            if len > 0
                @simd for i in 1:len
                    bp[i] = muladd(-Ux[base + i - 1], xj, bp[i])
                end
            end
        end
    elseif F.L.dense
        # Non-packed dense-backed factors: unpack and use BLAS triangular solves
        # (`bp` is pooled scratch and may be longer than `n`.)
        ML = Matrix(F.L)
        MU = Matrix(F.U)
        bpn = view(bp, 1:n)
        ldiv!(unitlower(ML), bpn)
        ldiv!(upper(MU), bpn)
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
            p = Lp[j] + 1
            p1 = Lp[j + 1] - 1
            while p + 3 <= p1
                r0 = Li[p]
                r1 = Li[p + 1]
                r2 = Li[p + 2]
                r3 = Li[p + 3]
                bp[r0] = muladd(-Lx[p], yj, bp[r0])
                bp[r1] = muladd(-Lx[p + 1], yj, bp[r1])
                bp[r2] = muladd(-Lx[p + 2], yj, bp[r2])
                bp[r3] = muladd(-Lx[p + 3], yj, bp[r3])
                p += 4
            end
            while p <= p1
                bp[Li[p]] = muladd(-Lx[p], yj, bp[Li[p]])
                p += 1
            end
        end
        # backward: U x = bp (diagonal is the last entry of each column)
        @inbounds for j in n:-1:1
            qlast = Up[j + 1] - 1
            xj = bp[j] / Ux[qlast]
            bp[j] = xj
            p = Up[j]
            p1 = qlast - 1
            while p + 3 <= p1
                r0 = Ui[p]
                r1 = Ui[p + 1]
                r2 = Ui[p + 2]
                r3 = Ui[p + 3]
                bp[r0] = muladd(-Ux[p], xj, bp[r0])
                bp[r1] = muladd(-Ux[p + 1], xj, bp[r1])
                bp[r2] = muladd(-Ux[p + 2], xj, bp[r2])
                bp[r3] = muladd(-Ux[p + 3], xj, bp[r3])
                p += 4
            end
            while p <= p1
                bp[Ui[p]] = muladd(-Ux[p], xj, bp[Ui[p]])
                p += 1
            end
        end
    end
    return bp
end

function ldiv!(F::LuFactor, b::AbstractVector; parallel=:auto)
    _resolve_serial(parallel, "the sparse solve")
    n = size(F.L, 1)
    _check_rhs_rows(n, b)
    R = F.R
    C = F.C
    p = F.p
    q = F.q
    bp = _acquire_scratch(eltype(b), :solve_bp, n)
    try
        # Fuse row scaling into the permutation gather (mirrors native solveCore).
        @inbounds for k in 1:n
            row = p[k]
            bp[k] = b[row] * R[row]
        end
        _lu_solve_triangular!(F, bp)
        # Fuse column scaling into the un-permutation scatter.
        @inbounds for k in 1:n
            col = q[k]
            b[col] = bp[k] * C[col]
        end
    finally
        _release_scratch!(eltype(b), :solve_bp, bp)
    end
    return b
end

function Base.:\(F::LuFactor{TF}, b::Vector{TB}; parallel=:auto) where {TF,TB}
    _resolve_serial(parallel, "the sparse solve")
    T2 = promote_type(TF, TB)
    n = size(F.L, 1)
    _check_rhs_rows(n, b)
    x = Vector{T2}(undef, n)
    bp = _acquire_scratch(T2, :solve_bp, n)
    R = F.R
    C = F.C
    p = F.p
    q = F.q
    try
        @inbounds for k in 1:n
            row = p[k]
            bp[k] = b[row] * R[row]
        end
        _lu_solve_triangular!(F, bp)
        @inbounds for k in 1:n
            col = q[k]
            x[col] = bp[k] * C[col]
        end
    finally
        _release_scratch!(T2, :solve_bp, bp)
    end
    return x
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
# Stdlib-style properties (as SparseArrays' `UmfpackLU`): `F.L`, `F.U`, `F.p`
# (row permutation), `F.q` (column permutation) and `F.Rs` (row scaling, the
# Jabr field `F.R`), with `(F.Rs .* A .* F.C')[F.p, F.q] ≈ F.L * F.U`.
function Base.getproperty(F::LuFactor, s::Symbol)
    s === :Rs && return getfield(F, :R)
    return getfield(F, s)
end
function Base.propertynames(::LuFactor, private::Bool=false)
    return (:L, :U, :p, :q, :Rs, :R, :C, (private ? (:ip, :iq) : ())...)
end

Base.size(F::LuFactor) = size(F.L)
Base.size(F::LuFactor, d::Integer) = size(F.L, d)

# `Matrix(F)` is the factored matrix `A`: `(R .* A .* C')[p, q] = L * U`.
function Base.Matrix(F::LuFactor)
    return _lu_unscale(Matrix(F.L * F.U), F.R, F.C, F.ip, F.iq)
end
# `A[i, j] = M[ip[i], iq[j]] / (R[i] * C[j])` for `M = (R .* A .* C')[p, q]`.
function _lu_unscale(M::Matrix, R::Vector, C::Vector, ip::Vector{Int}, iq::Vector{Int})
    n = size(M, 1)
    A = similar(M)
    @inbounds for j in 1:n, i in 1:n
        A[i, j] = M[ip[i], iq[j]] / (R[i] * C[j])
    end
    return A
end

factor_nnz(F::LuFactor) = nnz(F.L) + nnz(F.U)

# --- Adjoint / transpose solves (`F' \ b`, `transpose(F) \ b`) ---------------
#
# With `Â = R·A·C` and `Â[p, q] = M` (`M = L·U`, or KLU's block upper-triangular
# matrix), `A⁻¹ = C·Qᵀ·M⁻¹·P·R` where `P`/`Q` gather rows `p`/`q`. Hence
# `A⁻ᴴ = R̄·Pᵀ·M⁻ᴴ·Q·C̄` (and `A⁻ᵀ` without the conjugation): scale by `C` and
# gather by `q`, solve with `Mᴴ` (`Mᵀ`), scatter by `p` and scale by `R`. The
# scalings are real, and `cj` selects the adjoint (conjugating) solve.
@inline _cj(x, cj::Bool) = cj ? conj(x) : x

# `Mᴴ y = y` (or `Mᵀ`) in place for `M = L·U` (`L` unit lower, `U` upper):
# forward substitution with `Uᴴ`, then backward substitution with `Lᴴ`.
function _lu_adj_triangular!(L::SparseMatrixCSC, U::SparseMatrixCSC, y, cj::Bool)
    n = size(L, 1)
    if L.dense || U.dense
        # Dense-backed (packed or full) factors: read the entries in place
        # rather than unpacking two n×n matrices for every right-hand side.
        @inbounds for j in 1:n
            s = y[j]
            for i in 1:(j - 1)
                s -= _cj(_getindex(U, i, j), cj) * y[i]
            end
            d = _getindex(U, j, j)
            iszero(d) && throw(SingularException(j))
            y[j] = s / _cj(d, cj)
        end
        @inbounds for j in n:-1:1
            s = y[j]
            for i in (j + 1):n
                s -= _cj(_getindex(L, i, j), cj) * y[i]
            end
            y[j] = s
        end
        return y
    end
    Up = U.colptr
    Ui = U.rowval
    Ux = U.nzval
    @inbounds for j in 1:n
        s = y[j]
        d = zero(eltype(U))
        for t in Up[j]:(Up[j + 1] - 1)
            i = Ui[t]
            if i < j
                s -= _cj(Ux[t], cj) * y[i]
            elseif i == j
                d = Ux[t]
            end
        end
        iszero(d) && throw(SingularException(j))
        y[j] = s / _cj(d, cj)
    end
    Lp = L.colptr
    Li = L.rowval
    Lx = L.nzval
    @inbounds for j in n:-1:1
        s = y[j]
        for t in Lp[j]:(Lp[j + 1] - 1)
            i = Li[t]
            i > j && (s -= _cj(Lx[t], cj) * y[i])
        end
        y[j] = s
    end
    return y
end

# `Aᴴ x = b` (or `Aᵀ`) in place for a `LuFactor` of `A`.
function _lu_adj_ldiv!(F::LuFactor, b::AbstractVector, cj::Bool)
    n = size(F.L, 1)
    _check_rhs_rows(n, b)
    R = F.R
    C = F.C
    p = F.p
    q = F.q
    y = Vector{eltype(b)}(undef, n)
    @inbounds for k in 1:n
        col = q[k]
        y[k] = b[col] * _cj(C[col], cj)
    end
    _lu_adj_triangular!(F.L, F.U, y, cj)
    @inbounds for k in 1:n
        row = p[k]
        b[row] = y[k] * _cj(R[row], cj)
    end
    return b
end

Base.adjoint(F::LuFactor) = SparseAdjointFactor(F)
Base.transpose(F::LuFactor) = SparseTransposeFactor(F)

# Hermitian factors (Cholesky and LDLᵀ of a Hermitian matrix: `Aᴴ = A`, and
# `Aᵀ = conj(A)`): `F' === F`; a real factor's transpose is itself, a complex
# one solves `Aᵀ x = b` as `x = conj(A \ conj(b))`.
Base.adjoint(F::AbstractNativeLinearAlgebra) = F
Base.transpose(F::AbstractNativeLinearAlgebra{<:Real}) = F
Base.transpose(F::AbstractNativeLinearAlgebra) = SparseTransposeFactor(F)
function ldiv!(
    A::SparseTransposeFactor{<:Any,<:AbstractNativeLinearAlgebra},
    B::AbstractVecOrMat;
    parallel=:auto,
)
    _check_rhs_rows(size(A.parent, 1), B)
    conj!(B)
    try
        ldiv!(A.parent, B; parallel=parallel)
    catch
        # Argument errors (e.g. `parallel = true` on a vector) throw before the
        # solve touches `B`: hand the caller's right-hand side back unchanged.
        conj!(B)
        rethrow()
    end
    return conj!(B)
end
function Base.:\(
    A::SparseTransposeFactor{<:Any,<:AbstractNativeLinearAlgebra},
    B::AbstractVecOrMat;
    parallel=:auto,
)
    return ldiv!(A, _promote_rhs(A.parent, B); parallel=parallel)
end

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
    Lf = lq(M)  # dense LQ (M is a plain `Matrix`)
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
    Vp = F.V.colptr
    Vi = F.V.rowval
    Vx = F.V.nzval
    Vtau = F.tau
    @inbounds for k in 1:n
        _happly!(Vp, Vi, Vx, k, conj(Vtau[k]), y)
    end

    # z = R \ y[1:n] (column-oriented back substitution). The diagonal R[j,j] is
    # read by an explicit search so a rank-deficient (|diag| ≤ rtol·max|diag|)
    # diagonal — which the sparse R storage drops as an exact zero — is handled
    # as `z[j] = 0` (least-squares), instead of dividing by a wrong entry.
    # A deficient diagonal (exactly zero for `rtol = 0`) anywhere but in the
    # trailing position makes the plain substitution (z[j] = 0) not even a
    # least-squares solution, so the minimum-norm solution is taken instead.
    τ = _qr_rthresh(F, F.rtol)
    deficient = false
    @inbounds for j in 1:n
        qlast = Rp[j + 1] - 1
        if qlast >= Rp[j] && Ri[qlast] == j
            d = Rx[qlast]
        else
            d = zero(eltype(y))
            for p in Rp[j]:(Rp[j + 1] - 1)
                if Ri[p] == j
                    d = Rx[p]
                    break
                end
            end
        end
        if abs(d) <= τ
            deficient = true
            break
        end
    end
    deficient && return _qr_solve_deficient!(F, y, x)
    @inbounds for j in n:-1:1
        p0 = Rp[j]
        pend = Rp[j + 1] - 1
        if pend >= p0 && Ri[pend] == j
            d = Rx[pend]
            diag_last = true
        else
            d = zero(eltype(y))
            diag_last = false
            for p in p0:pend
                if Ri[p] == j
                    d = Rx[p]
                    break
                end
            end
        end
        if abs(d) <= τ
            y[j] = zero(eltype(y))
        else
            y[j] /= d
        end
        yj = y[j]
        if iszero(yj)
            continue
        end
        if diag_last
            np = pend - p0
            if np > 0
                rfirst = Ri[p0]
                if Ri[pend - 1] - rfirst == np - 1
                    r0 = rfirst - 1
                    @simd for t in 1:np
                        y[r0 + t] = muladd(-Rx[p0 + t - 1], yj, y[r0 + t])
                    end
                else
                    p = p0
                    while p + 3 <= pend - 1
                        i0 = Ri[p]
                        i1 = Ri[p + 1]
                        i2 = Ri[p + 2]
                        i3 = Ri[p + 3]
                        y[i0] = muladd(-Rx[p], yj, y[i0])
                        y[i1] = muladd(-Rx[p + 1], yj, y[i1])
                        y[i2] = muladd(-Rx[p + 2], yj, y[i2])
                        y[i3] = muladd(-Rx[p + 3], yj, y[i3])
                        p += 4
                    end
                    while p <= pend - 1
                        i0 = Ri[p]
                        y[i0] = muladd(-Rx[p], yj, y[i0])
                        p += 1
                    end
                end
            end
        else
            for p in p0:pend
                i = Ri[p]
                i == j && continue
                y[i] = muladd(-Rx[p], yj, y[i])
            end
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
        T = eltype(y)
        @inbounds for k in 1:n
            base = _dense_lower_pos(m, k, k)
            s = y[k]
            @simd for i in (k + 1):m
                s += conj(Vz[base + i - k]) * y[i]
            end
            s *= conj(tau[k])
            y[k] -= s
            @simd for i in (k + 1):m
                y[i] -= s * Vz[base + i - k]
            end
        end
        τ = _qr_rthresh(F, F.rtol)
        @inbounds for j in 1:n
            abs(Rz[_dense_upper_pos(j, j)]) <= τ && return _qr_solve_deficient!(F, y, x)
        end
        @inbounds for j in n:-1:1
            rbase = ((j - 1) * j) >> 1
            d = Rz[rbase + j]
            yj = abs(d) <= τ ? zero(eltype(y)) : y[j] / d
            y[j] = yj
            if !iszero(yj)
                @simd for i in 1:(j - 1)
                    y[i] -= Rz[rbase + i] * yj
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
        s = conj(tau[k]) * _sdot(v, yk)
        yk .-= s .* v
    end
    τ = _qr_rthresh(F, F.rtol)
    @inbounds for j in 1:n
        abs(Rmat[j, j]) <= τ && return _qr_solve_deficient!(F, y, x)
    end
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

# Minimum-norm least-squares finish of a QR solve with a deficient R diagonal:
# `y[1:n]` already holds `Qᴴ b`, so `z = R⁺ y[1:n]`, scattered to `x[q]`.
function _qr_solve_deficient!(F::QrFactor, y::AbstractVector, x::AbstractVector)
    n = F.n
    Rmat = Matrix(F.R)[1:n, 1:n]
    z = _dense_pinv(Rmat; rtol=_pinv_rtol(F.rtol, eltype(Rmat), n)) * y[1:n]
    @inbounds for k in 1:n
        x[F.q[k]] = z[k]
    end
    return x
end

# Tolerance for the pseudoinverse of a deficient triangular factor. With
# `rtol = 0` the deficiency is an exactly zero pivot, but the rank-revealing
# refactorization of the triangle only reproduces it up to rounding, so a
# roundoff-level threshold is used to recognize it.
function _pinv_rtol(rtol::Real, ::Type{T}, n::Int) where {T}
    rtol > 0 && return rtol
    return max(n, 1) * eps(float(real(T)))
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

function _qr_solve_alloc(F::QrFactor, b::AbstractVector)
    Base.require_one_based_indexing(b)
    length(b) == F.m || throw(
        DimensionMismatch(
            "RHS length $(length(b)) does not match the $(F.m) rows of the QR factor"
        ),
    )
    T2 = promote_type(eltype(F), eltype(b))
    y = _acquire_scratch(T2, :qr_solve_y, F.m)
    x = Vector{T2}(undef, F.n)
    try
        ip = F.iprow
        @inbounds for i in 1:F.m
            y[i] = b[ip[i]]
        end
        _qr_solve!(F, y, x)
    finally
        _release_scratch!(T2, :qr_solve_y, y)
    end
    return x
end

function ldiv!(F::QrFactor, b::AbstractVector; parallel=:auto)
    _resolve_serial(parallel, "the sparse solve")
    return _ldiv_into!(b, _qr_solve_alloc(F, b))
end

function ldiv!(F::QrFactor, B::AbstractMatrix; parallel=:auto)
    return _ldiv_into!(B, \(F, B; parallel=parallel))
end

function Base.:\(F::QrFactor, B::AbstractMatrix; parallel=:auto)
    Base.require_one_based_indexing(B)
    size(B, 1) == F.m ||
        throw(DimensionMismatch("RHS has $(size(B,1)) rows; expected $(F.m)"))
    T2 = promote_type(eltype(F), eltype(B))
    X = Matrix{T2}(undef, F.n, size(B, 2))
    enabled = _resolve_parallel(parallel)
    _parfor(1:size(B, 2), enabled) do c
        y = Vector{T2}(undef, F.m)
        @inbounds for i in 1:F.m
            y[i] = B[F.iprow[i], c]
        end
        return _qr_solve!(F, y, view(X, :, c))
    end
    return X
end

function Base.:\(F::QrFactor, b::AbstractVector; parallel=:auto)
    _resolve_serial(parallel, "the sparse solve")
    return _qr_solve_alloc(F, b)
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

# `Matrix(F)` is the factored matrix `A` (as `LinearAlgebra`): `A[:, q]` is
# `Q * [R; 0]` (the public `Q` already absorbs the internal row ordering).
function Base.Matrix(F::QrFactor{T}) where {T}
    m = getfield(F, :m)
    n = getfield(F, :n)
    R = Matrix(getfield(F, :R))::Matrix{T}
    X = fill!(Matrix{T}(undef, m, n), zero(T))
    copyto!(view(X, 1:size(R, 1), 1:size(R, 2)), R)
    lmul!(F.Q, X)
    return X[:, getfield(F, :iq)]
end

# ---------------------------------------------------------------------------
# LDLᵀ solves
# ---------------------------------------------------------------------------

@inline function _solve_dense_fwd_unit!(
    diag::Vector{TF}, do_::Int, xp::AbstractVector, f::Int, w::Int
) where {TF}
    if w <= 1
        return nothing
    elseif w == 3
        @inbounds begin
            d = do_
            x0 = xp[f]
            x1 = muladd(-diag[d + 1], x0, xp[f + 1])
            x2 = muladd(-diag[d + 5], x1, muladd(-diag[d + 2], x0, xp[f + 2]))
            xp[f + 1] = x1
            xp[f + 2] = x2
        end
        return nothing
    end
    @inbounds for k in 1:(w - 1)
        jb = do_ + (k - 1) * w
        _solve_axpy_sub!(xp, f + k, diag, jb + k, xp[f + k - 1], w - k)
    end
    return nothing
end

@inline function _solve_dense_bwd_unit!(
    diag::Vector{TF}, do_::Int, xp::AbstractVector, f::Int, w::Int
) where {TF}
    if w <= 1
        return nothing
    elseif w == 3
        @inbounds begin
            d = do_
            x2 = xp[f + 2]
            x1 = muladd(-conj(diag[d + 5]), x2, xp[f + 1])
            x0 = muladd(-conj(diag[d + 2]), x2, muladd(-conj(diag[d + 1]), x1, xp[f]))
            xp[f] = x0
            xp[f + 1] = x1
        end
        return nothing
    end
    @inbounds for k in w:-1:1
        jb = do_ + (k - 1) * w
        s = _solve_dot(diag, jb + k, xp, f + k, w - k)
        xp[f + k - 1] -= s
    end
    return nothing
end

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
    buf = _acquire_scratch(T, :solve_offdiag, 1024)

    try
        # Forward: L y = xp (L unit lower; scatter form, supernode index order is
        # topological). O(nnz(L)), no assembly-tree rebuild.
        @inbounds for j in 1:ns
            f = firstcol[j]
            w = lastcol[j] - f + 1
            do_ = diagptr[j]
            _solve_dense_fwd_unit!(diag, do_, xp, f, w)
            m = eptr[j + 1] - eptr[j]
            m == 0 && continue
            oo = offptr[j]
            e0 = eptr[j]
            contig = edata[e0 + m - 1] - edata[e0] == m - 1
            if contig
                r0 = edata[e0]
                for k in 1:w
                    _solve_axpy_sub!(xp, r0, offdiag, oo + (k - 1) * m, xp[f + k - 1], m)
                end
            elseif w == 1
                _solve_scatter_axpy!(xp, edata, e0, offdiag, oo, m, xp[f])
            elseif w == 3
                if m >= 8 && m <= 1024
                    _solve_offdiag_fwd_batched!(xp, edata, e0, offdiag, oo, f, 3, m, buf)
                else
                    x0 = xp[f]
                    x1 = xp[f + 1]
                    x2 = xp[f + 2]
                    t = 0
                    while t + 4 <= m
                        r0 = edata[e0 + t]
                        r1 = edata[e0 + t + 1]
                        r2 = edata[e0 + t + 2]
                        r3 = edata[e0 + t + 3]
                        xp[r0] = muladd(
                            -offdiag[oo + t],
                            x0,
                            muladd(
                                -offdiag[oo + m + t],
                                x1,
                                muladd(-offdiag[oo + 2m + t], x2, xp[r0]),
                            ),
                        )
                        xp[r1] = muladd(
                            -offdiag[oo + t + 1],
                            x0,
                            muladd(
                                -offdiag[oo + m + t + 1],
                                x1,
                                muladd(-offdiag[oo + 2m + t + 1], x2, xp[r1]),
                            ),
                        )
                        xp[r2] = muladd(
                            -offdiag[oo + t + 2],
                            x0,
                            muladd(
                                -offdiag[oo + m + t + 2],
                                x1,
                                muladd(-offdiag[oo + 2m + t + 2], x2, xp[r2]),
                            ),
                        )
                        xp[r3] = muladd(
                            -offdiag[oo + t + 3],
                            x0,
                            muladd(
                                -offdiag[oo + m + t + 3],
                                x1,
                                muladd(-offdiag[oo + 2m + t + 3], x2, xp[r3]),
                            ),
                        )
                        t += 4
                    end
                    while t < m
                        r = edata[e0 + t]
                        xp[r] = muladd(
                            -offdiag[oo + t],
                            x0,
                            muladd(
                                -offdiag[oo + m + t],
                                x1,
                                muladd(-offdiag[oo + 2m + t], x2, xp[r]),
                            ),
                        )
                        t += 1
                    end
                end
            elseif w >= 3 && m >= 8 && m <= 1024
                _solve_offdiag_fwd_batched!(xp, edata, e0, offdiag, oo, f, w, m, buf)
            else
                for k in 1:w
                    _solve_scatter_axpy!(
                        xp, edata, e0, offdiag, oo + (k - 1) * m, m, xp[f + k - 1]
                    )
                end
            end
        end

        # Backward: z = D⁻¹ y, gather L_offᴴ z, then unit-upper solve.
        @inbounds for j in ns:-1:1
            f = firstcol[j]
            w = lastcol[j] - f + 1
            m = eptr[j + 1] - eptr[j]
            do_ = diagptr[j]
            if w == 1
                s = zero(T)
                if m != 0
                    oo = offptr[j]
                    e0 = eptr[j]
                    contig = edata[e0 + m - 1] - edata[e0] == m - 1
                    if contig
                        s = _solve_dot(offdiag, oo, xp, edata[e0], m)
                    else
                        s = _solve_scatter_dot(xp, edata, e0, offdiag, oo, m)
                    end
                end
                xp[f] = xp[f] / diag[do_] - s
                continue
            end
            if w == 3
                z0 = xp[f] / diag[do_]
                z1 = xp[f + 1] / diag[do_ + 4]
                z2 = xp[f + 2] / diag[do_ + 8]
                s0 = zero(T)
                s1 = zero(T)
                s2 = zero(T)
                if m != 0
                    oo = offptr[j]
                    e0 = eptr[j]
                    contig = edata[e0 + m - 1] - edata[e0] == m - 1
                    if contig
                        r0 = edata[e0]
                        s0 = _solve_dot(offdiag, oo, xp, r0, m)
                        s1 = _solve_dot(offdiag, oo + m, xp, r0, m)
                        s2 = _solve_dot(offdiag, oo + 2m, xp, r0, m)
                    elseif m >= 8 && m <= 1024
                        xp[f] = z0
                        xp[f + 1] = z1
                        xp[f + 2] = z2
                        _solve_offdiag_bwd_batched!(
                            xp, edata, e0, offdiag, oo, f, 3, m, buf
                        )
                        z0 = xp[f]
                        z1 = xp[f + 1]
                        z2 = xp[f + 2]
                    else
                        t = 0
                        while t + 4 <= m
                            v0 = xp[edata[e0 + t]]
                            v1 = xp[edata[e0 + t + 1]]
                            v2 = xp[edata[e0 + t + 2]]
                            v3 = xp[edata[e0 + t + 3]]
                            s0 = muladd(conj(offdiag[oo + t]), v0, s0)
                            s1 = muladd(conj(offdiag[oo + m + t]), v0, s1)
                            s2 = muladd(conj(offdiag[oo + 2m + t]), v0, s2)
                            s0 = muladd(conj(offdiag[oo + t + 1]), v1, s0)
                            s1 = muladd(conj(offdiag[oo + m + t + 1]), v1, s1)
                            s2 = muladd(conj(offdiag[oo + 2m + t + 1]), v1, s2)
                            s0 = muladd(conj(offdiag[oo + t + 2]), v2, s0)
                            s1 = muladd(conj(offdiag[oo + m + t + 2]), v2, s1)
                            s2 = muladd(conj(offdiag[oo + 2m + t + 2]), v2, s2)
                            s0 = muladd(conj(offdiag[oo + t + 3]), v3, s0)
                            s1 = muladd(conj(offdiag[oo + m + t + 3]), v3, s1)
                            s2 = muladd(conj(offdiag[oo + 2m + t + 3]), v3, s2)
                            t += 4
                        end
                        while t < m
                            v0 = xp[edata[e0 + t]]
                            s0 = muladd(conj(offdiag[oo + t]), v0, s0)
                            s1 = muladd(conj(offdiag[oo + m + t]), v0, s1)
                            s2 = muladd(conj(offdiag[oo + 2m + t]), v0, s2)
                            t += 1
                        end
                    end
                end
                cur0 = z0 - s0
                cur1 = z1 - s1
                cur2 = z2 - s2
                x2 = cur2
                x1 = muladd(-conj(diag[do_ + 5]), x2, cur1)
                x0 = muladd(
                    -conj(diag[do_ + 2]), x2, muladd(-conj(diag[do_ + 1]), x1, cur0)
                )
                xp[f] = x0
                xp[f + 1] = x1
                xp[f + 2] = x2
                continue
            end
            # generic width: diagonal D⁻¹ scaling first (ancestors already solved)
            for k in 1:w
                xp[f + k - 1] /= diag[do_ + (k - 1) * (w + 1)]
            end
            if m != 0
                oo = offptr[j]
                e0 = eptr[j]
                contig = edata[e0 + m - 1] - edata[e0] == m - 1
                if contig
                    r0 = edata[e0]
                    for k in 1:w
                        s = _solve_dot(offdiag, oo + (k - 1) * m, xp, r0, m)
                        xp[f + k - 1] -= s
                    end
                elseif w >= 2 && m >= 8 && m <= 1024
                    _solve_offdiag_bwd_batched!(xp, edata, e0, offdiag, oo, f, w, m, buf)
                else
                    for k in 1:w
                        s = _solve_scatter_dot(xp, edata, e0, offdiag, oo + (k - 1) * m, m)
                        xp[f + k - 1] -= s
                    end
                end
            end
            _solve_dense_bwd_unit!(diag, do_, xp, f, w)
        end
    finally
        _release_scratch!(T, :solve_offdiag, buf)
    end

    return xp
end

function _solve_simplicial_ldl!(F::LdltSimplicialFactor, bp::AbstractVector)
    L = F.L
    D = getfield(F, :D)
    n = size(L, 1)
    Lp = L.colptr
    Li = L.rowval
    Lx = L.nzval

    # Forward: L y = bp (unit lower diagonal).
    @inbounds for j in 1:n
        yj = bp[j]
        p = Lp[j] + 1
        p1 = Lp[j + 1] - 1
        while p + 3 <= p1
            r0 = Li[p]
            r1 = Li[p + 1]
            r2 = Li[p + 2]
            r3 = Li[p + 3]
            bp[r0] = muladd(-Lx[p], yj, bp[r0])
            bp[r1] = muladd(-Lx[p + 1], yj, bp[r1])
            bp[r2] = muladd(-Lx[p + 2], yj, bp[r2])
            bp[r3] = muladd(-Lx[p + 3], yj, bp[r3])
            p += 4
        end
        while p <= p1
            r = Li[p]
            bp[r] = muladd(-Lx[p], yj, bp[r])
            p += 1
        end
    end
    # Diagonal scaling.
    @inbounds for j in 1:n
        bp[j] /= D[j]
    end
    # Backward: Lᴴ x = bp (unit upper diagonal).
    T = eltype(bp)
    @inbounds for j in n:-1:1
        s0 = zero(T)
        s1 = zero(T)
        s2 = zero(T)
        s3 = zero(T)
        p = Lp[j] + 1
        p1 = Lp[j + 1] - 1
        while p + 3 <= p1
            s0 = muladd(conj(Lx[p]), bp[Li[p]], s0)
            s1 = muladd(conj(Lx[p + 1]), bp[Li[p + 1]], s1)
            s2 = muladd(conj(Lx[p + 2]), bp[Li[p + 2]], s2)
            s3 = muladd(conj(Lx[p + 3]), bp[Li[p + 3]], s3)
            p += 4
        end
        while p <= p1
            s0 = muladd(conj(Lx[p]), bp[Li[p]], s0)
            p += 1
        end
        bp[j] -= (s0 + s1) + (s2 + s3)
    end
    return bp
end

_solve_ldlt_core!(F::LdltSimplicialFactor, bp, enabled) = _solve_simplicial_ldl!(F, bp)
_solve_ldlt_core!(F::LdltBunchKaufmanFactor, bp, enabled) = _solve_bk_ldlt!(F, bp)
_solve_ldlt_core!(F::LdltFactor, bp, enabled) = _solve_supernodal_ldl!(F, bp, enabled)

# The Bunch–Kaufman backends factor an exactly singular matrix (its zero
# pivots show in `inertia(F)`/`rank(F)`); solving with it throws, instead of
# dividing by the zero pivot. The unpivoted backends throw while factoring.
# `issuccess(F)` is `false` for such a singular factor (as
# `LinearAlgebra.BunchKaufman`).
_check_ldlt_solvable(::AbstractLdlt) = nothing
function _check_ldlt_solvable(F::LdltBunchKaufmanFactor)
    k = _bk_singular_pivot(F)
    k == 0 || throw(SingularException(k))
    return nothing
end

# First zero (1×1) or singular (2×2) pivot block of a Bunch–Kaufman factor; 0
# when it is nonsingular.
function _bk_singular_pivot(F::LdltBunchKaufmanFactor)
    F.inertia[3] == 0 && return 0
    D = F.Ddiag
    k = 1
    @inbounds while k <= length(D)
        if F.block2[k]
            iszero(_bk2_scaled(D[k], F.Dsub[k], D[k + 1])[5]) && return k
            k += 2
        else
            iszero(D[k]) && return k
            k += 1
        end
    end
    return 0
end

function ldiv!(F::AbstractLdlt, b::AbstractVector; parallel=:auto)
    enabled = _resolve_serial(parallel, "the sparse solve")
    p = _ldlt_p(F)
    _check_rhs_rows(length(p), b)
    _check_ldlt_solvable(F)
    bp = _acquire_scratch(eltype(b), :solve_bp, length(p))
    try
        @inbounds for k in 1:length(p)
            bp[k] = b[p[k]]
        end
        _solve_ldlt_core!(F, bp, enabled)
        @inbounds for k in 1:length(p)
            b[p[k]] = bp[k]
        end
    finally
        _release_scratch!(eltype(b), :solve_bp, bp)
    end
    return b
end

function Base.:\(F::AbstractLdlt{TF}, b::Vector{TB}; parallel=:auto) where {TF,TB}
    enabled = _resolve_serial(parallel, "the sparse solve")
    T2 = promote_type(TF, TB)
    p = _ldlt_p(F)
    n = length(p)
    _check_rhs_rows(n, b)
    _check_ldlt_solvable(F)
    x = Vector{T2}(undef, n)
    bp = _acquire_scratch(T2, :solve_bp, n)
    try
        @inbounds for k in 1:n
            bp[k] = b[p[k]]
        end
        _solve_ldlt_core!(F, bp, enabled)
        @inbounds for k in 1:n
            x[p[k]] = bp[k]
        end
    finally
        _release_scratch!(T2, :solve_bp, bp)
    end
    return x
end

function ldiv!(F::AbstractLdlt, B::AbstractMatrix; parallel=:auto)
    _check_rhs_rows(length(_ldlt_p(F)), B)
    _check_ldlt_solvable(F)
    enabled = _resolve_parallel(parallel)
    _parfor(1:size(B, 2), enabled) do c
        return _ldlt_col!(F, view(B, :, c), enabled)
    end
    return B
end

function _ldlt_col!(F::AbstractLdlt, b, enabled)
    p = _ldlt_p(F)
    bp = _acquire_scratch(eltype(b), :solve_bp, length(p))
    @inbounds for k in 1:length(p)
        bp[k] = b[p[k]]
    end
    _solve_ldlt_core!(F, bp, enabled)
    @inbounds for k in 1:length(p)
        b[p[k]] = bp[k]
    end
    _release_scratch!(eltype(b), :solve_bp, bp)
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
        p = Lp[j] + 1
        p1 = Lp[j + 1] - 1
        while p + 3 <= p1
            r0 = Li[p]
            r1 = Li[p + 1]
            r2 = Li[p + 2]
            r3 = Li[p + 3]
            bp[r0] = muladd(-Lx[p], yj, bp[r0])
            bp[r1] = muladd(-Lx[p + 1], yj, bp[r1])
            bp[r2] = muladd(-Lx[p + 2], yj, bp[r2])
            bp[r3] = muladd(-Lx[p + 3], yj, bp[r3])
            p += 4
        end
        while p <= p1
            r = Li[p]
            bp[r] = muladd(-Lx[p], yj, bp[r])
            p += 1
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
                # Scaled, overflow-safe 2×2 solve (see `_bk2_scaled`).
                s2, a_s, b_s, c_s, dets = _bk2_scaled(F.Ddiag[k], F.Dsub[k], F.Ddiag[k + 1])
                yk = bp[k]
                yk1 = bp[k + 1]
                bp[k] = ((c_s * yk - conj(b_s) * yk1) / s2) / dets
                bp[k + 1] = ((a_s * yk1 - b_s * yk) / s2) / dets
                k += 2
            end
        end
    end
    # backward: Lᴴ x = z (Lᴴ unit upper)
    T = eltype(bp)
    @inbounds for j in n:-1:1
        s0 = zero(T)
        s1 = zero(T)
        s2 = zero(T)
        s3 = zero(T)
        p = Lp[j] + 1
        p1 = Lp[j + 1] - 1
        while p + 3 <= p1
            s0 = muladd(conj(Lx[p]), bp[Li[p]], s0)
            s1 = muladd(conj(Lx[p + 1]), bp[Li[p + 1]], s1)
            s2 = muladd(conj(Lx[p + 2]), bp[Li[p + 2]], s2)
            s3 = muladd(conj(Lx[p + 3]), bp[Li[p + 3]], s3)
            p += 4
        end
        while p <= p1
            s0 = muladd(conj(Lx[p]), bp[Li[p]], s0)
            p += 1
        end
        bp[j] -= (s0 + s1) + (s2 + s3)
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

Base.size(F::LdltFactor) = (getfield(F, :n), getfield(F, :n))
Base.size(F::LdltFactor, d::Integer) = d == 1 || d == 2 ? getfield(F, :n) : 1
Base.size(F::LdltSimplicialFactor) = size(F.L)
Base.size(F::LdltSimplicialFactor, d::Integer) = size(F.L, d)
Base.size(F::LdltBunchKaufmanFactor) = size(F.L)
Base.size(F::LdltBunchKaufmanFactor, d::Integer) = size(F.L, d)

# Stdlib-style LDLᵀ properties (as `LinearAlgebra.LDLt`/`BunchKaufman`): the
# unit-lower `F.L`, the (block-)diagonal `F.D` as a sparse matrix and `F.p`,
# with `A[F.p, F.p] ≈ F.L * F.D * F.L'`. The simplicial factor's raw pivot
# vector is `getfield(F, :D)`.
function Base.getproperty(F::LdltSimplicialFactor, s::Symbol)
    s === :D && return _sparse_diagonal(getfield(F, :D))
    return getfield(F, s)
end
function Base.propertynames(::LdltSimplicialFactor, private::Bool=false)
    return (:L, :D, :p, (private ? (:ip,) : ())...)
end
function Base.getproperty(F::LdltFactor, s::Symbol)
    s === :L && return _supernodal_sparse_L(F, true)
    s === :D && return _sparse_diagonal(_ldlt_supernodal_d(F))
    return getfield(F, s)
end
function Base.propertynames(::LdltFactor, private::Bool=false)
    return (
        :L,
        :D,
        :p,
        (
            if private
                (
                    :n,
                    :firstcol,
                    :lastcol,
                    :extrows,
                    :diag,
                    :offdiag,
                    :diagptr,
                    :offptr,
                    :ip,
                )
            else
                ()
            end
        )...,
    )
end
function Base.getproperty(F::LdltBunchKaufmanFactor, s::Symbol)
    s === :D && return _bk_sparse_d(F)
    return getfield(F, s)
end
function Base.propertynames(::LdltBunchKaufmanFactor, private::Bool=false)
    return (:L, :D, :p, :inertia, (private ? (:Ddiag, :Dsub, :block2, :ip) : ())...)
end

# Diagonal of `D` of a supernodal LDLᵀ factor (stored on the diagonal of the
# unit-lower diagonal blocks).
function _ldlt_supernodal_d(F::LdltFactor)
    T = eltype(F)
    d = Vector{T}(undef, getfield(F, :n))
    firstcol = getfield(F, :firstcol)::Vector{Int}
    lastcol = getfield(F, :lastcol)::Vector{Int}
    @inbounds for j in eachindex(firstcol)
        Dd = _diag_block(F, j)
        for k in 1:(lastcol[j] - firstcol[j] + 1)
            d[firstcol[j] + k - 1] = Dd[k, k]
        end
    end
    return d
end

# Block-diagonal `D` of a Bunch–Kaufman factor: 1×1 blocks and Hermitian 2×2
# blocks `[a b̄; b c]` (see `LdltBunchKaufmanFactor`).
function _bk_sparse_d(F::LdltBunchKaufmanFactor)
    T = eltype(F)
    Ddiag = getfield(F, :Ddiag)
    Dsub = getfield(F, :Dsub)
    block2 = getfield(F, :block2)
    n = length(Ddiag)
    I = Int[]
    J = Int[]
    V = T[]
    for k in 1:n
        push!(I, k)
        push!(J, k)
        push!(V, Ddiag[k])
        if block2[k]
            push!(I, k + 1, k)
            push!(J, k, k + 1)
            push!(V, Dsub[k], conj(Dsub[k]))
        end
    end
    return SparseMatrixCSC(I, J, V, n, n)
end

# `Matrix(F)` is the factored matrix `A` (see the Cholesky `Matrix` above).
function Base.Matrix(F::Union{LdltSimplicialFactor,LdltFactor,LdltBunchKaufmanFactor})
    L = F.L
    return _unpermute_sym(Matrix(L * F.D * adjoint(L)), getfield(F, :p))
end

factor_nnz(F::LdltSimplicialFactor) = nnz(F.L) + length(getfield(F, :D))
function factor_nnz(F::LdltBunchKaufmanFactor)
    return nnz(F.L) + length(F.Ddiag) + count(identity, F.block2)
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
