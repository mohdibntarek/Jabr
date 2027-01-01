# Multifrontal Householder QR (Davis 2011; George & Heath 1980).
#
# The column elimination tree is traversed in postorder. Each node k owns a
# dense frontal matrix whose leading column is column k of A and whose trailing
# columns are the columns it shares with its ancestors. A Householder
# reflection is computed on the leading column and applied to the trailing
# block; the trailing block (the "contribution block", a Schur complement) is
# then extended-added into the parent's frontal. This keeps all arithmetic in
# dense frontals, in contrast to the simplicial backend.
#
# A row permutation `pinv` (Davis 2011, §6) is applied first so that every
# row's leftmost column lies in its own subtree, which makes the frontal row
# assignment well-defined.

"""
    multifrontal_qr(C, sym, q) -> QrFactor

Multifrontal QR factorization of the column-permuted matrix `C = A[:,q]`.
Produces the same `Q` (Householder) and `R` factors as `simplicial_qr`.
"""
function multifrontal_qr(
    C::SparseMatrixCSC, sym::SymbolicQr, q::Vector{Int}; rtol::Real=0.0, full::Bool=false
)
    m = sym.m
    n = sym.n
    T = eltype(C)

    parent = sym.parent
    post = sym.post
    children = etree_children(parent)

    # leftmost[r] = smallest column with a nonzero in row r
    leftmost = fill(n + 1, m)
    @inbounds for k in 1:n, p in C.colptr[k]:(C.colptr[k + 1] - 1)
        r = C.rowval[p]
        k < leftmost[r] && (leftmost[r] = k)
    end

    # row permutation so each row's leftmost column lies in its own subtree
    pinv, _ = qr_pinv(leftmost, parent)
    ipinv = invperm(pinv)
    C = _permute_rows(C, pinv)

    # leftmost on the permuted matrix
    leftmost = fill(n + 1, m)
    @inbounds for k in 1:n, p in C.colptr[k]:(C.colptr[k + 1] - 1)
        r = C.rowval[p]
        k < leftmost[r] && (leftmost[r] = k)
    end
    At = transpose(C)               # column r of At = (sorted) row r of C

    # rows assigned directly to each node (only strictly-below-diagonal rows;
    # row k itself is always the pivot and is added separately). Flattened into
    # one contiguous buffer (PackedRows) instead of n growing `Vector{Int}`.
    owncnt = zeros(Int, n)
    @inbounds for r in 1:m
        k = leftmost[r]
        (k <= n && r > k) && (owncnt[k] += 1)
    end
    ownptr = zeros(Int, n + 1)
    ownptr[1] = 1
    @inbounds for k in 1:n
        ownptr[k + 1] = ownptr[k] + owncnt[k]
    end
    owndata = Vector{Int}(undef, ownptr[n + 1] - 1)
    ownpos = copy(ownptr)
    @inbounds for r in 1:m
        k = leftmost[r]
        if k <= n && r > k
            owndata[ownpos[k]] = r
            ownpos[k] += 1
        end
    end
    ownrows = PackedRows(owndata, ownptr)

    rows = Vector{Vector{Int}}(undef, n)
    cols = Vector{Vector{Int}}(undef, n)
    # Each node's front is retained (its leading row/column hold R/V data that
    # is no longer needed by the parent); the parent reads the trailing
    # (nr-1)×(nc-1) contribution block in place, avoiding both a copy and a
    # second scratch allocation per node.
    Cblocks = Vector{Matrix{T}}(undef, n)

    # dense factor storage (assembled via COO)
    Vr = Int[]
    Vc = Int[]
    Vv = T[]
    Rr = Int[]
    Rc = Int[]
    Rv = T[]
    fill_est = sum(sym.colcount)
    est = max(length(C.nzval), fill_est)
    sizehint!(Vr, est)
    sizehint!(Vc, est)
    sizehint!(Vv, est)
    sizehint!(Rr, fill_est)
    sizehint!(Rc, fill_est)
    sizehint!(Rv, fill_est)
    tau = fill!(Vector{T}(undef, n), zero(T))

    # Dense index maps for frontal assembly, replacing per-frontal `Dict` lookups.
    # `cpos[j]`/`rpos[r]` give the dense position of column j / row r in the
    # current frontal; the stamp arrays (`cmark`/`rmark`, stamped with `k`, which
    # is unique in postorder) distinguish "present" from "absent" in O(1). The
    # same stamps deduplicate the column/row sets while they are collected, so
    # no per-node `sort!`/`unique!` allocation is needed.
    cpos = zeros(Int, n)
    rpos = zeros(Int, m)
    cmark = zeros(Int, n)
    rmark = zeros(Int, m)

    # No `try/finally` (it would block Mooncake from compiling a rule through the
    # factorization, see `_with_single_blas`): the scratch arena is released on
    # the normal path. An unexpected exception leaves the task-local buffer
    # un-reset; the next factorization call reuses and resets it.
    @inbounds for k in post
        # --- columns: k, the trailing columns of the pivot row k and of the
        #     own rows, and the trailing columns of the children ---
        cset = Int[k]
        cmark[k] = k
        for p in At.colptr[k]:(At.colptr[k + 1] - 1)
            j = At.rowval[p]
            if j > k && cmark[j] != k
                cmark[j] = k
                push!(cset, j)
            end
        end
        for r in ownrows[k]
            for p in At.colptr[r]:(At.colptr[r + 1] - 1)
                j = At.rowval[p]
                if j > k && cmark[j] != k
                    cmark[j] = k
                    push!(cset, j)
                end
            end
        end
        for c in children[k]
            for j in cols[c]
                if j != c && cmark[j] != k
                    cmark[j] = k
                    push!(cset, j)
                end
            end
        end
        cols[k] = cset
        nc = length(cset)
        for (idx, j) in enumerate(cset)
            cpos[j] = idx
        end

        # --- rows: pivot row k first, then own rows ∪ children trailing rows ---
        rset = Int[k]
        rmark[k] = k
        for r in ownrows[k]
            if rmark[r] != k
                rmark[r] = k
                push!(rset, r)
            end
        end
        for c in children[k]
            for r in rows[c]
                if r != c && rmark[r] != k
                    rmark[r] = k
                    push!(rset, r)
                end
            end
        end
        rows[k] = rset
        nr = length(rset)
        for (idx, r) in enumerate(rset)
            rpos[r] = idx
        end

        # --- assemble the dense frontal ---
        F = _bump_matrix_strided!(T, nr, nc)

        for r in ownrows[k]
            ridx = rpos[r]
            for p in At.colptr[r]:(At.colptr[r + 1] - 1)
                j = At.rowval[p]
                if cmark[j] == k
                    F[ridx, cpos[j]] = At.nzval[p]
                end
            end
        end

        # pivot row k: if it has no below-diagonal entries (leftmost ≥ k) its
        # values come straight from A; otherwise they arrive via contributions.
        if leftmost[k] >= k
            for p in At.colptr[k]:(At.colptr[k + 1] - 1)
                j = At.rowval[p]
                if cmark[j] == k
                    F[1, cpos[j]] = At.nzval[p]
                end
            end
        end

        for c in children[k]
            Cf = Cblocks[c]
            crows = rows[c]
            ccols = cols[c]
            nr_c = length(crows)
            nc_c = length(ccols)
            # Cf[1, :]/Cf[:, 1] are the child's pivot row/column (not part of
            # its contribution block); add the trailing Schur complement.
            for ci_local in 2:nc_c
                j = ccols[ci_local]
                jpos = cpos[j]
                for ri_local in 2:nr_c
                    r = crows[ri_local]
                    F[rpos[r], jpos] += Cf[ri_local, ci_local]
                end
            end
        end

        # --- Householder reflection on the leading column (column k) ---
        σ, τk = householder!(view(F, :, 1), 1, nr)
        tau[k] = τk

        # apply to the trailing columns: F[:,2:end] -= τ v (vᴴ F[:,2:end])
        if nc > 1
            v = view(F, :, 1)
            Ftr = view(F, :, 2:nc)
            if T <: BlasFloat
                w = _bump_matrix_raw_strided!(T, 1, nc - 1)
                _smul!(w, adjoint(v), Ftr)                 # w = vᴴ Ftr (gemv)
                w .*= τk
                _smul!(Ftr, v, w, -one(T), one(T))         # Ftr -= v w (gemm)
            else
                w = fill!(Vector{T}(undef, nc - 1), zero(T))
                @inbounds for j in 2:nc
                    s = zero(T)
                    for i in 1:nr
                        s += conj(F[i, 1]) * F[i, j]
                    end
                    w[j - 1] = τk * s
                end
                @inbounds for i in 1:nr
                    vi = F[i, 1]
                    for j in 2:nc
                        F[i, j] -= vi * w[j - 1]
                    end
                end
            end
        end

        # --- store V (Householder vector) and R ---
        @inbounds for (ridx, r) in enumerate(rset)
            v = F[ridx, 1]
            if ridx == 1 || !iszero(v)
                push!(Vr, r)
                push!(Vc, k)
                push!(Vv, v)
            end
        end
        @inbounds for (jidx, j) in enumerate(cols[k])
            if jidx == 1
                push!(Rr, k)
                push!(Rc, k)
                push!(Rv, σ)
            else
                v = F[1, jidx]
                !iszero(v) && (push!(Rr, k); push!(Rc, j); push!(Rv, v))
            end
        end

        # Keep the frontal for the parent's extended-add (its trailing block is
        # the contribution block).
        Cblocks[k] = F
    end
    _release_bump_buffer!()

    V = _csc_from_coo_nodup(m, n, Vr, Vc, Vv)
    R = _csc_from_coo_nodup(full ? m : n, n, Rr, Rc, Rv)
    return QrFactor(V, R, tau, q, invperm(q), ipinv, m, n, Float64(rtol), full, false)
end
