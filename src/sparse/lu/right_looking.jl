# Right-looking (fan-out) sparse LU with partial pivoting.
#
# Classic right-looking Gaussian elimination: at step k the pivot is chosen from
# the active column k (partial pivoting), the k-th column of L and row of U are
# formed, and the rank-one update L[k+1:n,k] · U[k,k+1:n] is scattered (fan-out)
# into the trailing submatrix. The factors L (unit lower), U (upper) and the row
# permutation p are stored sparsely; the result satisfies A[p,:] ≈ L·U.
#
# Array-based implementation: the active submatrix is stored as sorted
# per-column arrays instead of `Dict{Int,T}`. The fan-out merge writes into
# reusable scratch and swaps column buffers without per-entry `push!`. U is
# emitted as flat COO triplets in pivot order and assembled with a stable
# counting pass (rows are already emitted in ascending pivot-position order).

function right_looking_array_lu(
    A::SparseMatrixCSC, tol::Real=0.0, q::Vector{Int}=collect(1:size(A, 2))
)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("LU requires a square matrix"))
    T = eltype(A)
    nnzA = length(A.nzval)

    # Active columns: sorted rows and values, initialized from A.
    crows = Vector{Vector{Int}}(undef, n)
    cvals = Vector{Vector{T}}(undef, n)
    rowdeg = zeros(Int, n)
    @inbounds for p in 1:nnzA
        rowdeg[A.rowval[p]] += 1
    end
    rowcols = Vector{Vector{Int}}(undef, n)
    @inbounds for r in 1:n
        rc = Int[]
        sizehint!(rc, rowdeg[r])
        rowcols[r] = rc
    end
    @inbounds for j in 1:n
        s = A.colptr[j]
        e = A.colptr[j + 1] - 1
        len = e - s + 1
        cr = Vector{Int}(undef, len)
        cv = Vector{T}(undef, len)
        for t in 1:len
            p = s + t - 1
            r = A.rowval[p]
            cr[t] = r
            cv[t] = A.nzval[p]
            push!(rowcols[r], j)
        end
        crows[j] = cr
        cvals[j] = cv
    end

    cap = max(nnzA + n + 2, 64)
    Lp = Vector{Int}(undef, n + 1)
    Lp[1] = 1
    Li = Int[]
    Lx = T[]
    sizehint!(Li, cap)
    sizehint!(Lx, cap)
    Ur = Int[]
    Uc = Int[]
    Uv = T[]
    sizehint!(Ur, cap)
    sizehint!(Uc, cap)
    sizehint!(Uv, cap)
    p = zeros(Int, n)
    pinv = zeros(Int, n)

    lrows = Vector{Int}(undef, n)
    lvals = Vector{T}(undef, n)
    newrows = Vector{Int}(undef, n)
    newvals = Vector{T}(undef, n)

    @inbounds for k in 1:n
        cr = crows[k]
        cv = cvals[k]
        nc = length(cr)

        # partial pivot: largest |entry| among the active rows of column k
        pivot_row = 0
        amax = zero(T)
        for idx in 1:nc
            r = cr[idx]
            pinv[r] == 0 || continue
            v = cv[idx]
            if pivot_row == 0 || abs(v) > abs(amax)
                amax = v
                pivot_row = r
            end
        end
        pivot_row == 0 && throw(SingularException(k))
        pivot = amax
        iszero(pivot) && throw(SingularException(k))
        p[k] = pivot_row
        pinv[pivot_row] = k

        # U(k,k)
        push!(Ur, k)
        push!(Uc, k)
        push!(Uv, pivot)

        # L(k:n, k): unit diagonal + subdiagonal (emitted after the fan-out)
        Lp[k] = length(Li) + 1
        nl = 0
        for idx in 1:nc
            r = cr[idx]
            pinv[r] == 0 || continue
            lv = cv[idx] / pivot
            if !iszero(lv) && (tol <= 0 || abs(lv) > tol)
                nl += 1
                lrows[nl] = r
                lvals[nl] = lv
            end
        end

        # Fan-out over the columns that contain the pivot row: emit U(k,j) and
        # remove the frozen pivot row / subtract L(k) * U(k,j). The pivot row is
        # removed even when L(:,k) has no subdiagonal entries so its U entries
        # are never lost.
        for j in rowcols[pivot_row]
            j > k || continue
            cj = crows[j]
            vj = cvals[j]
            nj = length(cj)
            pos = searchsortedfirst(cj, pivot_row)
            (pos <= nj && cj[pos] == pivot_row) || continue
            uval = vj[pos]
            if !iszero(uval)
                push!(Ur, k)
                push!(Uc, j)
                push!(Uv, uval)
            end
            if nl == 0
                # Just remove the pivot-row entry from this trailing column.
                if pos < nj
                    copyto!(cj, pos, cj, pos + 1, nj - pos)
                    copyto!(vj, pos, vj, pos + 1, nj - pos)
                end
                resize!(cj, nj - 1)
                resize!(vj, nj - 1)
                continue
            end
            # merge lrows into cj, dropping the pivot-row entry
            a = 1
            b = 1
            newlen = 0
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
                        newlen += 1
                        newrows[newlen] = ib
                        newvals[newlen] = val
                    end
                    a += 1
                    b += 1
                elseif ia < ib
                    val = -lvals[a] * uval
                    if !iszero(val)
                        newlen += 1
                        newrows[newlen] = ia
                        newvals[newlen] = val
                        push!(rowcols[ia], j)
                    end
                    a += 1
                else
                    newlen += 1
                    newrows[newlen] = ib
                    newvals[newlen] = vj[b]
                    b += 1
                end
            end
            while a <= nl
                val = -lvals[a] * uval
                if !iszero(val)
                    newlen += 1
                    newrows[newlen] = lrows[a]
                    newvals[newlen] = val
                    push!(rowcols[lrows[a]], j)
                end
                a += 1
            end
            while b <= nj
                if cj[b] != pivot_row
                    newlen += 1
                    newrows[newlen] = cj[b]
                    newvals[newlen] = vj[b]
                end
                b += 1
            end
            resize!(cj, newlen)
            copyto!(cj, 1, newrows, 1, newlen)
            resize!(vj, newlen)
            copyto!(vj, 1, newvals, 1, newlen)
        end

        push!(Li, pivot_row)
        push!(Lx, one(T))
        for t in 1:nl
            push!(Li, lrows[t])
            push!(Lx, lvals[t])
        end
    end
    Lp[n + 1] = length(Li) + 1

    # Convert L's row indices to pivot order.
    @inbounds for t in 1:length(Li)
        Li[t] = pinv[Li[t]]
    end
    L = _csc_sort_rows!(n, n, Lp, Li, Lx)

    # Assemble U from flat COO triplets via stable counting sort by column
    # (rows for each column are already in ascending pivot-position order).
    unnz = length(Uc)
    ucnt = zeros(Int, n)
    @inbounds for t in 1:unnz
        ucnt[Uc[t]] += 1
    end
    Up = Vector{Int}(undef, n + 1)
    Up[1] = 1
    @inbounds for j in 1:n
        Up[j + 1] = Up[j] + ucnt[j]
    end
    Ui = Vector{Int}(undef, unnz)
    Ux = Vector{T}(undef, unnz)
    ufill = copy(Up)
    @inbounds for t in 1:unnz
        col = Uc[t]
        pos = ufill[col]
        Ui[pos] = Ur[t]
        Ux[pos] = Uv[t]
        ufill[col] = pos + 1
    end
    U = _csc_sort_rows!(n, n, Up, Ui, Ux)
    return LuFactor(L, U, p, invperm(p), q, invperm(q))
end
