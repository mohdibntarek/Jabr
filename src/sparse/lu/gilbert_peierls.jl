# Gilbert–Peierls left-looking sparse LU with partial pivoting.
#
# Clean-room implementation of the algorithm of Gilbert & Peierls (1988),
# "Sparse partial pivoting in time proportional to arithmetic operations"
# (also described in Davis, "Direct Methods for Sparse Linear Systems", §6.5).
#
# For each column k, the permuted column of A is scattered into a dense work
# vector; the reach of column k through the nonzero pattern of L is found with a
# depth-first search (this is what makes the algorithm proportional to the
# number of floating-point operations rather than O(n) per column); the forward
# substitution is done over the reach in topological order; then the subdiagonal
# part is pivoted and split into U(1:k, k) and L(k+1:n, k). L and U store
# *original* row indices during the factorization; L's rows are converted to
# pivot order at the end, so that `A[p, :] ≈ L * U` with unit lower-triangular
# `L`.

"""
    gilbert_peierls_lu(A, tol = 0.0) -> LuFactor

Sparse LU factorization `A[p, :] ≈ L * U` of the square matrix `A` by the
left-looking Gilbert–Peierls algorithm with partial pivoting. `L` is unit
lower-triangular, `U` upper-triangular, and `p` the row permutation. Entries of
`L` smaller than `tol` in magnitude (relative to the pivot) are dropped.
"""
function gilbert_peierls_lu(
    A::SparseMatrixCSC, tol::Real=0.0, q::Vector{Int}=collect(1:size(A, 2)); hint::Int=0
)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("LU requires a square matrix"))
    T = eltype(A)

    # `hint` is the analyzed symbolic fill for the *combined* L+U factors;
    # each of L and U receives roughly half of it. Reserve up front so the
    # numeric phase does not repeatedly grow four buffers and copy them.
    cap = max(nnz(A) + n, hint > 0 ? (hint + 1) >>> 1 : 0)
    Lp = Int[1]
    Li = Int[]
    Lx = T[]
    Up = Int[1]
    Ui = Int[]
    Ux = T[]
    sizehint!(Li, cap)
    sizehint!(Lx, cap)
    sizehint!(Ui, cap)
    sizehint!(Ux, cap)
    sizehint!(Lp, n + 1)
    sizehint!(Up, n + 1)

    pinv = zeros(Int, n)  # pinv[i] = pivot index of row i (1-based), or 0 if not pivotal
    p = zeros(Int, n)    # p[k] = original row of the k-th pivot

    zT = zero(T)
    zr = zero(real(T))
    x = fill!(Vector{T}(undef, n), zT)
    marked = zeros(Int, n)  # marked[J] = k: column J is in the current reach
    stack = zeros(Int, n)   # reach columns in topological order
    xmark = zeros(Int, n)   # xmark[i] = k: row i is in the current nonzero pattern
    pattern = zeros(Int, n) # rows with x[i] != 0
    dfs_node = zeros(Int, n) # iterative reach DFS frame stacks
    dfs_edge = zeros(Int, n)

    @inbounds for k in 1:n
        # scatter column k of A into x, recording the nonzero pattern
        np = 0
        for c in A.colptr[k]:(A.colptr[k + 1] - 1)
            i = A.rowval[c]
            x[i] += A.nzval[c]
            if xmark[i] != k
                xmark[i] = k
                np += 1
                pattern[np] = i
            end
        end

        # Iterative depth-first search of the reach of column k, preserving
        # the recursive postorder (mark on push, emit after all descendants).
        top = n
        for c in A.colptr[k]:(A.colptr[k + 1] - 1)
            i = A.rowval[c]
            J0 = pinv[i]
            J0 == 0 && continue
            marked[J0] == k && continue
            marked[J0] = k
            sp = 1
            dfs_node[1] = J0
            dfs_edge[1] = Lp[J0] + 1
            while sp > 0
                u = dfs_node[sp]
                eq = dfs_edge[sp]
                qend = Lp[u + 1] - 1
                descended = false
                while eq <= qend
                    r = Li[eq]
                    eq += 1
                    pj = pinv[r]
                    if pj != 0 && marked[pj] != k
                        marked[pj] = k
                        dfs_edge[sp] = eq
                        sp += 1
                        dfs_node[sp] = pj
                        dfs_edge[sp] = Lp[pj] + 1
                        descended = true
                        break
                    end
                end
                if !descended
                    stack[top] = u
                    top -= 1
                    sp -= 1
                end
            end
        end

        # forward substitution over the reach, in topological order
        for j in (top + 1):n
            J = stack[j]
            i = p[J]
            xj = x[i]
            iszero(xj) && continue
            for q in (Lp[J] + 1):(Lp[J + 1] - 1)
                r = Li[q]
                x[r] -= Lx[q] * xj
                if xmark[r] != k
                    xmark[r] = k
                    np += 1
                    pattern[np] = r
                end
            end
        end

        # pivot: largest |x[i]| among the non-pivotal nonzero rows
        ipiv = -1
        a = zr
        for j in 1:np
            i = pattern[j]
            pinv[i] == 0 || continue
            t = abs(x[i])
            if t > a
                a = t
                ipiv = i
            end
        end
        ipiv == -1 && throw(SingularException(k))
        pivot = x[ipiv]
        iszero(pivot) && throw(SingularException(k))

        # Mark the pivot first, then emit both U and L in one pass over the
        # nonzero pattern (U entries for pivotal rows, L multipliers for the
        # remaining rows) instead of scanning the pattern three times.
        pinv[ipiv] = k
        p[k] = ipiv
        push!(Li, ipiv)
        push!(Lx, one(T))
        for j in 1:np
            i = pattern[j]
            v = x[i]
            iszero(v) && continue
            pi = pinv[i]
            if pi != 0
                push!(Ui, pi)
                push!(Ux, v)
            else
                lv = v / pivot
                if tol <= 0 || abs(lv) > tol
                    push!(Li, i)
                    push!(Lx, lv)
                end
            end
        end
        push!(Up, length(Ui) + 1)
        push!(Lp, length(Li) + 1)

        # clear x for the pattern rows
        for j in 1:np
            x[pattern[j]] = zT
        end
    end

    # convert L's row indices to pivot order
    @inbounds for q in 1:length(Li)
        Li[q] = pinv[Li[q]]
    end

    L = _csc_sort_rows!(n, n, Lp, Li, Lx)
    U = _csc_sort_rows!(n, n, Up, Ui, Ux)
    return LuFactor(L, U, p, invperm(p), q, invperm(q))
end

# Depth-first search of the reach: mark column J, recurse through the pivot
# columns of its subdiagonal rows, and push J onto `stack` *after* its children
# (post-order), filling `stack` from the end (`top` decrements). The resulting
# `stack[top+1:n]` is already in topological order (etree descendants before
# their ancestors) for the forward substitution, so no separate sort is needed.
function _gp_reach!(J::Int, Lp, Li, pinv, marked, stack, top, k)
    marked[J] == k && return top
    marked[J] = k
    @inbounds for q in (Lp[J] + 1):(Lp[J + 1] - 1)
        r = Li[q]
        pinv[r] != 0 && (top = _gp_reach!(pinv[r], Lp, Li, pinv, marked, stack, top, k))
    end
    stack[top] = J
    top -= 1
    return top
end
