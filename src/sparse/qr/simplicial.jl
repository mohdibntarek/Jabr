# Simplicial (column-by-column) left-looking Householder QR.
#
# This is the George–Heath algorithm: for each column k, scatter the column of
# A, apply every previously computed Householder H_j whose reflection reaches
# column k (the symbolic reach of AᴴA), then form the Householder reflection for
# the tail and store R(1:k,k). The rows are first permuted with `qr_pinv`
# (Davis 2011, §6), which matches every pivot column with a row whose leftmost
# column lies in its subtree; this makes the structural reach the standard
# elimination-tree reach of AᴴA (no spurious fill from unmatched pivot rows).
#
# The row permutation and the permuted CSC pattern are cached by matrix pattern
# (values are refreshed through a source-index map), avoiding a per-call COO
# sort of the row-permuted matrix.

struct _QrSimGeom
    pinv::Vector{Int}
    iprow::Vector{Int}
    rowval::Vector{Int}
    src::Vector{Int}
end

function _qr_sim_geom(C::SparseMatrixCSC, parent::Vector{Int})
    tag = (:qr_sim_geom,)
    hit = _cache_get(_QR_SIM_CACHE, C, tag)
    hit !== nothing && return hit::_QrSimGeom
    m, n = size(C)
    leftmost = fill(n + 1, m)
    cp = C.colptr
    rv = C.rowval
    @inbounds for k in 1:n
        for p in cp[k]:(cp[k + 1] - 1)
            r = rv[p]
            k < leftmost[r] && (leftmost[r] = k)
        end
    end
    pinv, _ = qr_pinv(leftmost, parent)
    iprow = invperm(pinv)
    nnzC = length(C.nzval)
    rowval = Vector{Int}(undef, nnzC)
    src = Vector{Int}(undef, nnzC)
    @inbounds for j in 1:n
        s = cp[j]
        e = cp[j + 1] - 1
        len = e - s + 1
        len <= 0 && continue
        if len == 1
            p = s
            rowval[s] = pinv[rv[p]]
            src[s] = p
            continue
        end
        idx = Vector{Int}(undef, len)
        for t in 1:len
            idx[t] = s + t - 1
        end
        sort!(idx; by=p -> pinv[rv[p]])
        for t in 1:len
            p = idx[t]
            rowval[s + t - 1] = pinv[rv[p]]
            src[s + t - 1] = p
        end
    end
    geom = _QrSimGeom(pinv, iprow, rowval, src)
    _cache_put!(_QR_SIM_CACHE, C, tag, geom)
    return geom
end

"""
    simplicial_qr(C, sym, q) -> QrFactor

Factor the column-permuted matrix `C = A[:,q]` (whose symbolic structure is
`sym`) as `C = Q * R` with Householder reflections. `Q` is represented by the
Householder vectors `V` and scalars `tau`; `R` is the upper-triangular factor.
"""
function simplicial_qr(
    C::SparseMatrixCSC, sym::SymbolicQr, q::Vector{Int}; rtol::Real=0.0, full::Bool=false
)
    m = sym.m
    n = sym.n
    T = eltype(C)
    reach = sym.reach                 # ascending prior Householders per column
    geom = _qr_sim_geom(C, sym.parent)
    iprow = geom.iprow
    cp_colptr = C.colptr
    cp_rowval = geom.rowval
    cp_nzval = _acquire_scratch(T, :qr_sim_vals, length(geom.src))
    @inbounds for t in 1:length(geom.src)
        cp_nzval[t] = C.nzval[geom.src[t]]
    end

    Vp = zeros(Int, n + 1)
    Vp[1] = 1
    Vi = Int[]
    Vx = T[]
    tau = fill!(Vector{T}(undef, n), zero(T))

    Rr = Int[]
    Rc = Int[]
    Rv = T[]
    fill_est = sum(sym.colcount)
    est = max(length(C.nzval), fill_est)
    sizehint!(Vi, est)
    sizehint!(Vx, est)
    sizehint!(Rr, fill_est)
    sizehint!(Rc, fill_est)
    sizehint!(Rv, fill_est)

    x = fill!(Vector{T}(undef, m), zero(T))
    mark = zeros(Int, m)
    touched = Int[]
    sup = Int[]

    @inbounds for k in 1:n
        empty!(touched)
        for p in cp_colptr[k]:(cp_colptr[k + 1] - 1)
            r = cp_rowval[p]
            if mark[r] != k
                mark[r] = k
                push!(touched, r)
            end
            x[r] = cp_nzval[p]
        end

        # Apply every Householder whose reflection reaches column k, in the
        # ascending order in which they were constructed. Track every touched
        # row so the tail Householder only scans its actual support.
        for j in reach[k]
            τ = tau[j]
            s = zero(T)
            p0 = Vp[j]
            p1 = Vp[j + 1] - 1
            for p in p0:p1
                r = Vi[p]
                if mark[r] != k
                    mark[r] = k
                    push!(touched, r)
                end
                s += conj(Vx[p]) * x[r]
            end
            s *= τ
            if !iszero(s)
                for p in p0:p1
                    x[Vi[p]] -= Vx[p] * s
                end
            end
        end

        # Store the upper part of R(:,k) (rows < k) and collect the row support
        # of the Householder tail (rows >= k; the pivot row k is always in it).
        empty!(sup)
        push!(sup, k)
        for r in touched
            if r < k
                v = x[r]
                if !iszero(v)
                    push!(Rr, r)
                    push!(Rc, k)
                    push!(Rv, v)
                end
                x[r] = zero(T)
            elseif r > k
                push!(sup, r)
            end
        end
        if mark[k] != k
            mark[k] = k
            push!(touched, k)
        end

        σ, τk = householder_support!(x, k, sup)
        tau[k] = τk
        push!(Rr, k)
        push!(Rc, k)
        push!(Rv, σ)

        # Store v_k in V(:,k) (v[k] == 1 by construction).
        push!(Vi, k)
        push!(Vx, x[k])
        x[k] = zero(T)
        for r in sup
            r > k || continue
            v = x[r]
            if !iszero(v)
                push!(Vi, r)
                push!(Vx, v)
            end
            x[r] = zero(T)
        end
        Vp[k + 1] = length(Vi) + 1

        # Reset any remaining touched rows (e.g. rows < k or zeroed entries).
        for r in touched
            x[r] = zero(T)
        end
    end
    _release_scratch!(T, :qr_sim_vals, cp_nzval)

    V = SparseMatrixCSC(m, n, Vp, Vi, Vx)
    R = _csc_from_coo_nodup(full ? m : n, n, Rr, Rc, Rv)
    return QrFactor(V, R, tau, q, invperm(q), iprow, m, n, Float64(rtol), full, false)
end
