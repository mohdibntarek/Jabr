# Left-looking supernodal sparse LU with partial pivoting (SuperLU-style).
#
# Columns are grouped into supernodes (maximal chains parent[k] == k+1 of the
# column elimination tree of AᴴA). Each supernode assembles its diagonal block
# A[f:l,f:l] and the external rows below it, gathers the L·U updates of all its
# descendant supernodes (left-looking), then factors the diagonal block with a
# dense LU using partial pivoting over all rows of the frontal matrix (dynamic
# pivoting). The factors are returned in the same LuFactor (sparse L, U, p) form
# as the other backends.

"""
    supernodal_lu(A, tol = 0.0, pivot = :full) -> LuFactor

Left-looking supernodal sparse LU with partial pivoting. Produces `A[p,:] ≈ L·U`
with `L` unit lower-triangular, `U` upper-triangular, and `p` the row
permutation.

`pivot = :full` (default) does dynamic partial pivoting over all rows of each
supernode's frontal matrix (SuperLU-style); `pivot = :within` confines pivoting
to each supernode's diagonal block.
"""
function supernodal_lu(
    A::SparseMatrixCSC,
    tol::Real=0.0,
    pivot::Symbol=:full,
    q::Vector{Int}=collect(1:size(A, 2));
    supernode_min::Int=16,
    max_width::Int=_lu_supernode_cap(size(A, 1)),
    enabled::Bool=false,
)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("LU requires a square matrix"))
    full = pivot === :full
    full ||
        pivot === :within ||
        throw(ArgumentError("unknown pivoting strategy :$pivot (use :full or :within)"))
    full && return _supernodal_lu_faer(
        A, tol, q; supernode_min=supernode_min, max_width=max_width, enabled=enabled
    )
    return _within_rowperm_lu(A, q) do Ar
        return _supernodal_lu_legacy(
            Ar, tol, pivot, q; supernode_min=supernode_min, max_width=max_width
        )
    end
end

# `pivot = :within` restricts pivoting to each supernode's diagonal block, whose
# candidate rows are the rows `f:l` of the matrix handed to the backend. `A` is
# already column-permuted (`A = A₀[:, q]`), so the rows are permuted the same
# way (`A₀[q, q]`) to put the diagonal of `A₀[:, q]` in those blocks; otherwise
# a fill-reducing `q` leaves unrelated (often structurally zero) rows there and
# nonsingular matrices fail with `SingularException`. The backend's row pivots
# refer to `A₀[q, :]` and are mapped back to rows of `A₀`.
function _within_rowperm_lu(f::F, A::SparseMatrixCSC, q::Vector{Int}) where {F}
    all(k -> q[k] == k, eachindex(q)) && return f(A)
    Ar = transpose(_permute_columns(transpose(A), q))
    Fr = f(Ar)
    p = q[Fr.p]
    return LuFactor(Fr.L, Fr.U, p, invperm(p), Fr.q, Fr.iq)
end

function _supernodal_lu_legacy(
    A::SparseMatrixCSC,
    tol::Real=0.0,
    pivot::Symbol=:full,
    q::Vector{Int}=collect(1:size(A, 2));
    supernode_min::Int=16,
    max_width::Int=_lu_supernode_cap(size(A, 1)),
)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("LU requires a square matrix"))
    T = eltype(A)
    full = pivot === :full
    full ||
        pivot === :within ||
        throw(ArgumentError("unknown pivoting strategy :$pivot (use :full or :within)"))

    parent = etree_ata(A)
    pos, subsize = _etree_pos(parent)
    sup_first, sup_last, col2sup = _lu_supernodes(
        parent, supernode_min; max_width=max_width
    )
    ns = length(sup_first)

    # supernodal assembly tree (children have smaller first columns)
    childrensup = [Int[] for _ in 1:ns]
    for s in 1:ns
        pc = parent[sup_last[s]]
        if pc != 0
            push!(childrensup[col2sup[pc]], s)
        end
    end
    # all descendants of each supernode
    descendants = [Int[] for _ in 1:ns]
    for s in 1:ns
        list = Int[]
        for c in childrensup[s]
            push!(list, c)
            append!(list, descendants[c])
        end
        descendants[s] = list
    end

    # leftmost[r] = first nonzero column of row r, and the etree ancestor paths
    leftmost = fill(n + 1, n)
    @inbounds for c in 1:n
        for p in A.colptr[c]:(A.colptr[c + 1] - 1)
            r = A.rowval[p]
            c < leftmost[r] && (leftmost[r] = c)
        end
    end
    # Rows bucketed by the postorder position of their leftmost column: the
    # external rows of a supernode are the active rows whose leftmost column
    # lies in the subtree of l = sup_last[s], so only that interval is scanned.
    rows_by_pos = [Int[] for _ in 1:n]
    @inbounds for r in 1:n
        lm = leftmost[r]
        if 1 <= lm <= n
            push!(rows_by_pos[pos[lm]], r)
        end
    end
    At = _transpose_cached(A)

    # per-supernode dense factors and frontal geometry
    Ld = Vector{Matrix{T}}(undef, ns)
    Ud = Vector{Matrix{T}}(undef, ns)
    rows_s = Vector{Vector{Int}}(undef, ns)
    cols_s = Vector{Vector{Int}}(undef, ns)

    Lr = Int[]
    Lc = Int[]
    Lv = T[]
    Ur = Int[]
    Uc = Int[]
    Uv = T[]
    nz = length(A.nzval)
    sizehint!(Lr, nz)
    sizehint!(Lc, nz)
    sizehint!(Lv, nz)
    sizehint!(Ur, nz)
    sizehint!(Uc, nz)
    sizehint!(Uv, nz)
    p = zeros(Int, n)
    pinv = zeros(Int, n)

    # Dense stamp arrays (no per-frontal `Dict`): `rpos`/`cpos` map global
    # row/column indices to dense frontal positions, and `rmark`/`cmark`
    # (stamped with the supernode index `s`) do O(1) membership tests.
    rpos = zeros(Int, n)
    cpos = zeros(Int, n)
    rmark = zeros(Int, n)
    cmark = zeros(Int, n)

    # Reused scratch buffers (no per-descendant heap allocation).
    E = Int[]
    C = Int[]
    ridx = Int[]
    cidx = Int[]
    ridx_d = Int[]
    cidx_d = Int[]

    # No `try/finally` (it would block Mooncake from compiling a rule through the
    # factorization, see `_with_single_blas`): the Bumper scratch is released on
    # the normal path. An unexpected exception leaves the task-local buffer
    # un-reset; the next factorization call reuses and resets it.
    @inbounds for s in 1:ns
        f, l = sup_first[s], sup_last[s]
        w = l - f + 1

        # active diagonal rows and the active non-diagonal rows of this
        # supernode's column subtree (external rows r > l plus rows r < f that
        # were displaced out of an earlier supernode by dynamic pivoting).
        diagrows = [r for r in f:l if pinv[r] == 0]
        empty!(E)
        lo_pos = pos[l] - subsize[l] + 1
        hi_pos = pos[l]
        for pp in lo_pos:hi_pos
            for r in rows_by_pos[pp]
                (f <= r <= l) && continue
                pinv[r] == 0 || continue
                push!(E, r)
            end
        end
        sort!(E)
        rows = vcat(diagrows, E)
        nr = length(rows)

        # contributing columns
        empty!(C)
        _append_ancestors!(C, parent, l)
        for r in rows
            for p in At.colptr[r]:(At.colptr[r + 1] - 1)
                j = At.rowval[p]
                j > l && push!(C, j)
            end
        end
        sort!(C)
        unique!(C)
        cols = vcat(collect(f:l), C)
        nc = w + length(C)

        F = _bump_matrix_strided!(T, nr, nc)
        for (i, r) in enumerate(rows)
            rpos[r] = i
            rmark[r] = s
        end
        for (j, cj) in enumerate(cols)
            cpos[cj] = j
            cmark[cj] = s
        end

        # assemble from A (all entries; the descendants' L·U updates below then
        # reduce the flowed rows to their Schur-complement values)
        for (ri, r) in enumerate(rows)
            for p2 in At.colptr[r]:(At.colptr[r + 1] - 1)
                j = At.rowval[p2]
                cmark[j] == s && (F[ri, cpos[j]] = At.nzval[p2])
            end
        end

        # left-looking: gather the descendants' L·U updates
        for d in descendants[s]
            Ldd = Ld[d]
            Udd = Ud[d]
            rd = rows_s[d]
            cd = cols_s[d]
            empty!(ridx)
            empty!(cidx)
            empty!(ridx_d)
            empty!(cidx_d)
            for (i, r) in enumerate(rd)
                rmark[r] == s && (push!(ridx, rpos[r]); push!(ridx_d, i))
            end
            for (j, c) in enumerate(cd)
                cmark[c] == s && (push!(cidx, cpos[c]); push!(cidx_d, j))
            end
            isempty(ridx) && continue
            isempty(cidx) && continue
            wd = sup_last[d] - sup_first[d] + 1
            # update: F[ridx, cidx] -= Ld[ridx_in_d, 1:wd] * Ud[1:wd, cidx_in_d]
            G = _bump_matrix_raw_strided!(T, length(ridx), length(cidx))
            mul!(G, view(Ldd, ridx_d, 1:wd), view(Udd, 1:wd, cidx_d))
            for (ii, ri) in enumerate(ridx), (jj, ci) in enumerate(cidx)
                F[ri, ci] -= G[ii, jj]
            end
        end

        # dense tall LU with partial pivoting over the leading w columns
        _tall_lu!(F, rows, w, full)

        # store L and U, and record the pivots
        for kk in 1:w
            k = f + kk - 1
            push!(Lr, rows[kk])
            push!(Lc, k)
            push!(Lv, one(T))
            for i in (kk + 1):nr
                lv = F[i, kk]
                if !iszero(lv) && (tol <= 0 || abs(lv) > tol)
                    push!(Lr, rows[i])
                    push!(Lc, k)
                    push!(Lv, lv)
                end
            end
            for jj in kk:nc
                uv = F[kk, jj]
                if !iszero(uv)
                    push!(Ur, rows[kk])
                    push!(Uc, cols[jj])
                    push!(Uv, uv)
                end
            end
            p[k] = rows[kk]
            pinv[rows[kk]] = k
        end

        # Keep the dense L and U blocks for the descendants' gather. Tree
        # roots are never descendants of a later supernode, so their large
        # dense blocks need not be retained.
        if parent[sup_last[s]] != 0
            Ld[s] = F[1:nr, 1:w]
            Ud[s] = F[1:w, 1:nc]
            rows_s[s] = rows
            cols_s[s] = cols
        end
    end
    _release_bump_buffer!()

    @inbounds for q in 1:length(Lr)
        Lr[q] = pinv[Lr[q]]
    end
    @inbounds for q in 1:length(Ur)
        Ur[q] = pinv[Ur[q]]
    end

    L = _csc_from_coo_nodup(n, n, Lr, Lc, Lv)
    U = _csc_from_coo_nodup(n, n, Ur, Uc, Uv)
    return LuFactor(L, U, p, invperm(p), q, invperm(q))
end
