# Right-looking (fan-out) sparse LU with partial pivoting.
#
# Classic right-looking Gaussian elimination: at step k the pivot is chosen from
# the active column k (partial pivoting), the k-th column of L and row of U are
# formed, and the rank-one update L[k+1:n,k] · U[k,k+1:n] is scattered (fan-out)
# into the trailing submatrix. The factors L (unit lower), U (upper) and the row
# permutation p are stored sparsely; the result satisfies A[p,:] ≈ L·U.

# Array-based right-looking LU: the active submatrix is stored as sorted
# per-column arrays instead of `Dict{Int,T}`. The fan-out rank-one update is a
# merge of the (sorted) L-column
# rows into each touched column, so every entry is visited once per update and no
# hashing/boxing is done. Pivoted rows are removed from the active columns as
# they are frozen (their U entries are emitted into the COO U triplets), so the
# active columns shrink and the merge never re-copies stale entries. A row→column
# transpose (`rowcols`) locates the columns touched by each pivot in O(|U[k,:]|)
# instead of scanning every trailing column.
function right_looking_array_lu(A::SparseMatrixCSC, tol::Real = 0.0,
                                q::Vector{Int} = collect(1:size(A, 2)))
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("LU requires a square matrix"))
    T = eltype(A)

    crows = [A.rowval[A.colptr[j]:(A.colptr[j + 1] - 1)] for j in 1:n]
    cvals = [A.nzval[A.colptr[j]:(A.colptr[j + 1] - 1)] for j in 1:n]
    rowcols = [Int[] for _ in 1:n]
    for j in 1:n
        for r in crows[j]
            push!(rowcols[r], j)
        end
    end

    Lp = Int[1]
    Li = Int[]
    Lx = T[]
    Ur = Int[]
    Uc = Int[]
    Uv = T[]
    p = zeros(Int, n)
    pinv = zeros(Int, n)

    lrows = Int[]
    lvals = T[]
    newrows = Int[]
    newvals = T[]
    sizehint!(Li, nnz(A)); sizehint!(Lx, nnz(A))
    sizehint!(Ur, nnz(A)); sizehint!(Uc, nnz(A)); sizehint!(Uv, nnz(A))
    sizehint!(newrows, nnz(A)); sizehint!(newvals, nnz(A))

    @inbounds for k in 1:n
        cr = crows[k]
        cv = cvals[k]
        nc = length(cr)

        # partial pivot: largest |entry| among the active rows of column k
        pivot_row = 0
        amax = zero(T)
        for idx in 1:nc
            pinv[cr[idx]] == 0 || continue
            v = cv[idx]
            if pivot_row == 0 || abs(v) > abs(amax)
                amax = v
                pivot_row = cr[idx]
            end
        end
        pivot_row == 0 && throw(SingularException(k))
        pivot = amax
        iszero(pivot) && throw(SingularException(k))
        p[k] = pivot_row
        pinv[pivot_row] = k

        # U(:,k): already-pivoted rows (original indices) + U(k,k) = pivot
        for idx in 1:nc
            r = cr[idx]
            if pinv[r] != 0 && r != pivot_row && !iszero(cv[idx])
                push!(Ur, r) # COV_EXCL_LINE
                push!(Uc, k) # COV_EXCL_LINE
                push!(Uv, cv[idx]) # COV_EXCL_LINE
            end
        end
        push!(Ur, pivot_row)
        push!(Uc, k)
        push!(Uv, pivot)

        # L(k:n, k): unit diagonal + subdiagonal (collected, pushed after fan-out)
        push!(Li, pivot_row)
        push!(Lx, one(T))
        empty!(lrows)
        empty!(lvals)
        for idx in 1:nc
            r = cr[idx]
            pinv[r] == 0 || continue
            lv = cv[idx] / pivot
            if !iszero(lv) && (tol <= 0 || abs(lv) > tol)
                push!(lrows, r)
                push!(lvals, lv)
            end
        end

        # fan-out over the columns that have a pivot-row entry (O(|U[k,:]|)):
        # emit U[k,j] and subtract L[i,k]·U[k,j] from each such column.
        if !isempty(lrows)
            nl = length(lrows)
            for j in rowcols[pivot_row]
                j > k || continue
                cj = crows[j]
                vj = cvals[j]
                nj = length(cj)
                pos = searchsortedfirst(cj, pivot_row)
                (pos <= nj && cj[pos] == pivot_row) || continue
                uval = vj[pos]
                if !iszero(uval)
                    push!(Ur, pivot_row)
                    push!(Uc, j)
                    push!(Uv, uval)
                end
                # merge lrows into cj, dropping the pivot-row entry (now frozen)
                empty!(newrows)
                empty!(newvals)
                a = 1
                b = 1
                while a <= nl && b <= nj
                    ia = lrows[a]
                    ib = cj[b]
                    if ib == pivot_row
                        b += 1
                        continue
                    end
                    if ia == ib
                        val = vj[b] - lvals[a] * uval
                        if !iszero(val)
                            push!(newrows, ib)
                            push!(newvals, val)
                        end
                        a += 1
                        b += 1
                    elseif ia < ib
                        val = -lvals[a] * uval
                        if !iszero(val)
                            push!(newrows, ia)
                            push!(newvals, val)
                            push!(rowcols[ia], j)
                        end
                        a += 1
                    else
                        push!(newrows, ib)
                        push!(newvals, vj[b])
                        b += 1
                    end
                end
                while a <= nl
                    val = -lvals[a] * uval
                    if !iszero(val)
                        push!(newrows, lrows[a])
                        push!(newvals, val)
                        push!(rowcols[lrows[a]], j)
                    end
                    a += 1
                end
                while b <= nj
                    if cj[b] != pivot_row
                        push!(newrows, cj[b])
                        push!(newvals, vj[b])
                    end
                    b += 1
                end
                resize!(cj, length(newrows))
                copyto!(cj, newrows)
                resize!(vj, length(newvals))
                copyto!(vj, newvals)
            end
        end

        for (i, lv) in zip(lrows, lvals)
            push!(Li, i)
            push!(Lx, lv)
        end
        push!(Lp, length(Li) + 1)
    end

    @inbounds for q in 1:length(Li)
        Li[q] = pinv[Li[q]]
    end
    @inbounds for q in 1:length(Ur)
        Ur[q] = pinv[Ur[q]]
    end

    L = SparseMatrixCSC(n, n, Lp, Li, Lx)
    U = _csc_from_coo_nodup(n, n, Ur, Uc, Uv)
    return LuFactor(L, U, p, invperm(p), q, invperm(q))
end
