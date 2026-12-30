# Simplicial (column-by-column) left-looking Householder QR.
#
# This is the George–Heath algorithm: for each column k, scatter the column of
# A, apply every previously computed Householder H_j whose reflection reaches
# column k (the symbolic reach of AᴴA), then form the Householder reflection for
# the tail and store R(1:k,k). The rows are first permuted with `qr_pinv`
# (Davis 2011, §6), which matches every pivot column with a row whose leftmost
# column lies in its subtree; this makes the structural reach the standard
# elimination-tree reach of AᴴA (no spurious fill from unmatched pivot rows).
# The numeric loop tracks the touched row support of the current column so the
# Householder is built only over its support instead of scanning all rows.

"""
    simplicial_qr(C, sym, q) -> QrFactor

Factor the column-permuted matrix `C = A[:,q]` (whose symbolic structure is
`sym`) as `C = Q * R` with Householder reflections. `Q` is represented by the
Householder vectors `V` and scalars `tau`; `R` is the upper-triangular factor.
"""
function simplicial_qr(C::SparseMatrixCSC, sym::SymbolicQr, q::Vector{Int};
                       rtol::Real = 0.0, full::Bool = false)
    m = sym.m
    n = sym.n
    T = eltype(C)
    reach = sym.reach                 # ascending prior Householders per column

    # Row permutation: every row's leftmost column lies in its own subtree, so
    # each column's pivot row is a genuine row of its subtree and the R/V
    # patterns are the standard symbolic patterns of AᴴA.
    leftmost = fill(n + 1, m)
    @inbounds for k in 1:n, p in C.colptr[k]:(C.colptr[k + 1] - 1)
        r = C.rowval[p]
        k < leftmost[r] && (leftmost[r] = k)
    end
    pinv, _ = qr_pinv(leftmost, sym.parent)
    Cp = _permute_rows(C, pinv)
    iprow = invperm(pinv)

    Vp = zeros(Int, n + 1)
    Vp[1] = 1
    Vi = Int[]
    Vx = T[]
    tau = fill!(Vector{T}(undef, n), zero(T))

    Rr = Int[]
    Rc = Int[]
    Rv = T[]
    fill_est = sum(sym.colcount)
    est = max(length(Cp.nzval), fill_est)
    sizehint!(Vi, est); sizehint!(Vx, est)
    sizehint!(Rr, fill_est); sizehint!(Rc, fill_est)
    sizehint!(Rv, fill_est)

    x = fill!(Vector{T}(undef, m), zero(T))
    mark = zeros(Int, m)
    touched = Int[]
    sup = Int[]

    @inbounds for k in 1:n
        empty!(touched)
        for p in Cp.colptr[k]:(Cp.colptr[k + 1] - 1)
            r = Cp.rowval[p]
            if mark[r] != k
                mark[r] = k
                push!(touched, r)
            end
            x[r] = Cp.nzval[p]
        end

        # Apply every Householder whose reflection reaches column k, in the
        # ascending order in which they were constructed. Track every touched
        # row so the tail Householder only scans its actual support.
        for j in reach[k]
            τ = tau[j]
            s = zero(T)
            p0 = Vp[j]; p1 = Vp[j + 1] - 1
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
        else
            # k was touched; it is already in `touched` and will be reset below.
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

    V = SparseMatrixCSC(m, n, Vp, Vi, Vx)
    R = _csc_from_coo_nodup(full ? m : n, n, Rr, Rc, Rv)
    return QrFactor(V, R, tau, q, invperm(q), iprow, m, n, Float64(rtol), full, false)
end
