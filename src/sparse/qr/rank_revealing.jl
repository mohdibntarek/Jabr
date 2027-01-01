# Rank-revealing sparse QR via Businger–Golub column pivoting.
#
# A right-looking Householder QR: at step k the remaining column with the largest
# norm is pivoted into position k and reduced, so the diagonal of R is
# (approximately) monotonically non-increasing. That makes rank detection by the
# `rtol` threshold exact in the rank-revealing sense (the deficient columns are
# exactly the trailing ones), in contrast to the fill-reducing COLAMD ordering,
# which only reorders columns without revealing rank.
#
# Because the pivot order is chosen dynamically there is no static symbolic
# phase; the structure of R is discovered numerically. This is the standard
# Businger–Golub algorithm (Golub & Van Loan, "Matrix Computations", §5.4.1)
# specialized to sparse columns.

# Dense LAPACK fast path for BlasFloat inputs (Float32/Float64/ComplexF32/
# ComplexF64). LAPACK `geqp3!` implements the same Businger–Golub column
# pivoting with blocked BLAS-3 updates; real reflectors use real tau, complex
# reflectors use LAPACK's complex tau convention `H = I - tau v vᴴ` (handled by
# the Q operator's conjugate-tau Qᴴ path). Repack into the same dense-backed
# `QrFactor` representation as `dense_qr`. Gated by matrix size so a large
# sparse input never materializes a dense m×n buffer.
const _RR_DENSE_MAX_ELEMS = 4_000_000

"""
    rank_revealing_qr(A::SparseMatrixCSC; rtol = nothing, full = false, initial_perm = nothing) -> QrFactor

Businger–Golub rank-revealing QR factorization `A[:, q] = Q R` with column
pivoting: each step pivots the remaining column of largest norm into place, so
`|R[1,1]| ≥ |R[2,2]| ≥ …` (approximately) and the numerical rank is revealed by
the diagonal of `R`. `q` is the rank-revealing column permutation (in contrast
to `qr`'s default fill-reducing COLAMD ordering). `rtol` and `full` are as in
`qr`; `rtol = nothing` (default) is `min(m, n)·eps(real(T))` relative to
`|R[1,1]|`, and `rtol = 0` gives exact detection.

`initial_perm` (optional 1-based `p[new] = old`) is a custom column permutation
of length `n` applied *before* pivoting (equivalent to running the pivoting QR
on `A[:, initial_perm]`); the returned `F.q` is the composed permutation
`initial_perm[q_pivot]` and `A[:, F.q] = Q R` still holds.
"""
function rank_revealing_qr(
    A::SparseMatrixCSC;
    rtol::Union{Real,Nothing}=nothing,
    full::Bool=false,
    initial_perm=nothing,
)
    m, n = size(A)
    rtol = _resolve_qr_rtol(rtol, :rank_revealing, eltype(A), m, n)
    m >= n || throw(
        DimensionMismatch("QR requires a matrix with at least as many rows as columns")
    )
    p0 = _validate_perm(initial_perm, n, "perm")
    if p0 !== nothing
        ident = true
        @inbounds for k in 1:n
            if p0[k] != k
                ident = false
                break
            end
        end
        if !ident
            C = _permute_columns(A, p0)
            F = rank_revealing_qr(C; rtol=rtol, full=full)
            q = Vector{Int}(undef, n)
            @inbounds for k in 1:n
                q[k] = p0[F.q[k]]
            end
            return QrFactor(
                F.V, F.R, F.tau, q, invperm(q), F.iprow, F.m, F.n, F.rtol, F.full, true
            )
        end
    end
    T = eltype(A)
    Tr = real(T)

    q = collect(1:n)

    # Working (reduced) column tails: `tailrows[j]`/`tailvals[j]` hold the sparse,
    # row-sorted entries of column j at rows ≥ k (the current step) — the part of
    # the column not yet captured in R. Initialized to the raw columns.
    tailrows = Vector{Vector{Int}}(undef, n)
    tailvals = Vector{Vector{T}}(undef, n)
    cnorms = zeros(Tr, n)
    for j in 1:n
        cnt = A.colptr[j + 1] - A.colptr[j]
        rr = Vector{Int}(undef, cnt)
        vv = Vector{T}(undef, cnt)
        @inbounds for (t, p) in enumerate(A.colptr[j]:(A.colptr[j + 1] - 1))
            rr[t] = A.rowval[p]
            vv[t] = A.nzval[p]
        end
        tailrows[j] = rr
        tailvals[j] = vv
        cnorms[j] = _scaled_norm_range(vv, 1, length(vv))
    end

    # R column accumulators (row, val), appended in increasing row order.
    Rcol = [Tuple{Int,T}[] for _ in 1:n]

    # Householder storage (same layout as `simplicial_qr`).
    Vp = zeros(Int, n + 1)
    Vp[1] = 1
    Vi = Int[]
    Vx = T[]
    tau = fill!(Vector{T}(undef, n), zero(T))

    # Dense scratch: `x` holds the current Householder vector v (v[k] = 1) during
    # the right-looking update; `d` is a scatter buffer for one column tail at a
    # time.
    x = fill!(Vector{T}(undef, m), zero(T))
    d = fill!(Vector{T}(undef, m), zero(T))
    workrows = Int[]
    workvals = T[]

    @inbounds for k in 1:n
        # 1. pivot: the remaining column of largest norm.
        p = k
        for j in (k + 1):n
            cnorms[j] > cnorms[p] && (p = j)
        end
        if p != k
            q[k], q[p] = q[p], q[k]
            tailrows[k], tailrows[p] = tailrows[p], tailrows[k]
            tailvals[k], tailvals[p] = tailvals[p], tailvals[k]
            cnorms[k], cnorms[p] = cnorms[p], cnorms[k]
            Rcol[k], Rcol[p] = Rcol[p], Rcol[k]
        end

        # 2. scatter the pivot column's tail and form H_k using its sparse
        # support (support rows are >= k in the maintained tail invariant).
        for t in eachindex(tailrows[k])
            x[tailrows[k][t]] = tailvals[k][t]
        end
        sup = Int[k]
        for r in tailrows[k]
            r > k && push!(sup, r)
        end
        σ, τk = householder_support!(x, k, sup)
        tau[k] = τk
        push!(Rcol[k], (k, σ))

        # 3. support of the Householder vector is exactly `sup`: entries
        # outside it are structurally zero and householder_support! preserves
        # the support (scaling nonzero tails by 1/β).
        vsup = sup

        # 4. apply H_k = I − τk·v·vᴴ to every remaining column and downdate its
        #    norm: the entry in row k becomes R[k,j], and the new tail norm is the
        #    old tail norm minus |R[k,j]|² (H_k is unitary).
        for j in (k + 1):n
            trows = tailrows[j]
            tvals = tailvals[j]
            for t in eachindex(trows)
                d[trows[t]] = tvals[t]
            end

            dot = zero(T)
            for r in vsup
                dot += conj(x[r]) * d[r]
            end
            Rkj = d[k] - τk * dot
            !iszero(Rkj) && push!(Rcol[j], (k, Rkj))

            for r in vsup
                d[r] -= τk * dot * x[r]
            end

            # Rebuild tail_j from the sorted union of old tail rows > k and vsup
            # rows > k, reusing the previous tail vectors through a work pair
            # (no per-update allocations or sort/unique).
            empty!(workrows)
            empty!(workvals)
            it = 1
            nt = length(trows)
            while it <= nt && trows[it] <= k
                d[trows[it]] = zero(T)
                it += 1
            end
            iv = 1
            nv = length(vsup)
            while iv <= nv && vsup[iv] <= k
                iv += 1
            end
            last_r = 0
            while it <= nt || iv <= nv
                if iv > nv || (it <= nt && trows[it] < vsup[iv])
                    r = trows[it]
                    it += 1
                elseif it > nt || vsup[iv] < trows[it]
                    r = vsup[iv]
                    iv += 1
                else
                    r = trows[it]
                    it += 1
                    iv += 1
                end
                r == last_r && continue
                last_r = r
                vr = d[r]
                d[r] = zero(T)
                if !iszero(vr)
                    push!(workrows, r)
                    push!(workvals, vr)
                end
            end
            for rr in vsup
                rr > k && (d[rr] = zero(T))
            end
            tailrows[j], workrows = workrows, trows
            tailvals[j], workvals = workvals, tvals
            newrows = tailrows[j]
            newvals = tailvals[j]
            if isempty(newvals)
                cnorms[j] = zero(Tr)
            else
                cnorms[j] = _scaled_norm_range(newvals, 1, length(newvals))
            end
            d[k] = zero(T)
        end

        # 5. store v_k in V (v[k] = 1 by construction).
        push!(Vi, k)
        push!(Vx, x[k])
        for r in vsup
            r > k && (push!(Vi, r); push!(Vx, x[r]))
        end
        Vp[k + 1] = length(Vi) + 1

        # 6. reset the Householder-vector scratch.
        for r in vsup
            x[r] = zero(T)
        end
        for t in eachindex(tailrows[k])
            x[tailrows[k][t]] = zero(T)
        end
    end

    # Assemble R (upper-triangular, rows 1..n; padded to m rows when `full`).
    Rr = Int[]
    Rc = Int[]
    Rv = T[]
    nz = sum(length(c) for c in Rcol)
    sizehint!(Rr, nz)
    sizehint!(Rc, nz)
    sizehint!(Rv, nz)
    for j in 1:n
        for (i, v) in Rcol[j]
            push!(Rr, i)
            push!(Rc, j)
            push!(Rv, v)
        end
    end

    V = _csc_sort_rows!(m, n, Vp, Vi, Vx)
    R = _csc_from_coo_nodup(full ? m : n, n, Rr, Rc, Rv; sorted_cols=true)
    return QrFactor(V, R, tau, q, invperm(q), collect(1:m), m, n, Float64(rtol), full, true)
end
