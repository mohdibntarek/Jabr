# Static-diagonal supernodal LU for structurally symmetric matrices.
#
# When the sparsity pattern of A (including its diagonal) is symmetric, the
# no-pivot LU fill pattern on a symmetric permutation is identical to the
# Cholesky fill pattern of that pattern (Duff & Reid 1983; Davis 2006 §6).
# We can therefore reuse the relaxed supernodal symbolic structure and a
# multifrontal Cholesky-like assembly tree: each supernode owns a square frontal
# block over its internal columns and external rows. The leading diagonal block
# is factored with a blocked no-pivot LU; the off-diagonal solve and trailing
# Schur complement use BLAS-3. A pivot-growth guard rejects ill-conditioned
# diagonal pivots and lets the caller fall back to partial-pivoting LU, so this
# is only an exact acceleration path when diagonal pivoting is numerically safe.

# Structural check: the pattern is symmetric and every diagonal entry exists.
function _has_symmetric_pattern_diag(A::SparseMatrixCSC)
    n = A.n
    cp = A.colptr
    rv = A.rowval
    @inbounds for j in 1:n
        found = false
        for p in cp[j]:(cp[j + 1] - 1)
            i = rv[p]
            if i == j
                found = true
            else
                # binary search for column j in row i's column
                lo = cp[i]; hi = cp[i + 1] - 1
                hit = false
                while lo <= hi
                    mid = (lo + hi) >>> 1
                    r = rv[mid]
                    if r == j
                        hit = true
                        break
                    elseif r < j
                        lo = mid + 1
                    else
                        hi = mid - 1
                    end
                end
                hit || return false
            end
        end
        found || return false
    end
    return true
end

# Blocked no-pivot LU of the leading `w` columns of the square `nr × nr`
# frontal block stored in the upper-left of `W` (with leading dimension
# `stride(W, 2)`). Returns false if a pivot violates the growth guard.
function _nopivot_lu_leading!(W::Matrix{T}, nr::Int, w::Int,
                              piv_tol::Real) where {T}
    nb = 32
    tol_abs = convert(real(T), piv_tol)
    @inbounds for k in 1:nb:w
        kb = min(nb, w - k + 1)
        kend = k + kb - 1
        # Factor the tall panel W[k:nr, k:k+kb-1] without pivoting.
        for j in k:kend
            piv = W[j, j]
            apiv = abs(piv)
            colmax = apiv
            for i in (j + 1):nr
                a = abs(W[i, j])
                a > colmax && (colmax = a)
            end
            (isfinite(apiv) && apiv > tol_abs * colmax && apiv > zero(real(T))) || return false
            invp = one(T) / piv
            for i in (j + 1):nr
                W[i, j] *= invp
            end
            for col in (j + 1):kend
                u = W[j, col]
                iszero(u) && continue
                for i in (j + 1):nr
                    W[i, col] = muladd(-W[i, j], u, W[i, col])
                end
            end
        end
        tail = kend + 1
        tail > nr && continue
        L11 = unitlower(view(W, k:kend, k:kend))
        U12 = view(W, k:kend, tail:nr)
        ldiv!(L11, U12)
        L21 = view(W, tail:nr, k:kend)
        A22 = view(W, tail:nr, tail:nr)
        _smul!(A22, L21, U12, -one(T), one(T))
    end
    return true
end

# Attempt the structurally-symmetric no-pivot supernodal LU. `S` is the scaled
# matrix, `q` the column permutation (also used as row permutation in the
# returned factor since no row interchanges are made). Returns `nothing` when
# the diagonal is numerically unsuitable, in which case the regular pivoting
# backend must be used.
function _sympattern_lu(S::SparseMatrixCSC{T}, q::Vector{Int}, iq::Vector{Int},
                        supernode_min::Int, R, Cs) where {T}
    n = S.n
    B = _permute_sym(S, q, iq)
    sym = symbolic(B; supernode_min=supernode_min, relax=true, relax_fill=0.5)
    setup = children_setup(sym, sym.fund_first, sym.fund_last, sym.fund_col2super)
    firstcol = setup.firstcol
    lastcol = setup.lastcol
    extrows = setup.extrows
    childrensuper = setup.childrensuper
    ns = length(firstcol)

    fill_est = max(length(B.nzval), sum(sym.colcount))
    maxfront = 0
    @inbounds for j in 1:ns
        nf = lastcol[j] - firstcol[j] + 1 + length(extrows[j])
        nf > maxfront && (maxfront = nf)
    end
    # Do not allocate an oversized dense workspace for a very sparse factor.
    maxfront * maxfront <= 4 * fill_est || return nothing

    W = _bump_matrix_raw_strided!(T, maxfront, maxfront)
    # One flat arena-backed buffer for all child contribution blocks; the
    # contribution of supernode j starts at contrib_ptr[j] (column-major m×m).
    contrib_ptr = Vector{Int}(undef, ns + 1)
    contrib_ptr[1] = 1
    @inbounds for j in 1:ns
        mj = length(extrows[j])
        contrib_ptr[j + 1] = contrib_ptr[j] + mj * mj
    end
    total_contrib = contrib_ptr[ns + 1] - 1
    contrib_data = total_contrib > 0 ?
        _bump_matrix_raw_strided!(T, total_contrib, 1) : Matrix{T}(undef, 0, 1)

    # L is emitted directly in CSC order (columns and rows ascending).
    Lp = Vector{Int}(undef, n + 1)
    Lp[1] = 1
    Li = Vector{Int}(undef, fill_est)
    Lx = Vector{T}(undef, fill_est)
    nl = 0
    lpc = 1

    # U structural pattern = transpose of the Cholesky pattern of the symmetric
    # sparsity pattern. Its columns are filled by direct pointer advance during
    # supernode emission (rows arrive ascending), so no COO triplets or sorting
    # are needed.
    ucnt = zeros(Int, n)
    for p in 1:length(sym.Li)
        ucnt[sym.Li[p]] += 1
    end
    Up = Vector{Int}(undef, n + 1)
    Up[1] = 1
    @inbounds for j in 1:n
        Up[j + 1] = Up[j] + ucnt[j]
    end
    nnzU = Up[n + 1] - 1
    Ui = Vector{Int}(undef, nnzU)
    Ucur = Vector{Int}(undef, n)
    @inbounds for j in 1:n
        Ucur[j] = Up[j]
    end
    @inbounds for c in 1:n
        for p in sym.Lp[c]:(sym.Lp[c + 1] - 1)
            r = sym.Li[p]
            pos = Ucur[r]
            Ui[pos] = c
            Ucur[r] = pos + 1
        end
    end
    @inbounds for j in 1:n
        Ucur[j] = Up[j]
    end
    Ux = Vector{T}(undef, nnzU)
    has_zero_u = false

    rpos = zeros(Int, n)
    rmark = zeros(Int, n)
    mapbuf = Int[]

    # Supernode indices follow ascending columns; every parent index is larger
    # than its children, so ascending order is topological. It also makes the
    # emitted L columns and U row entries monotonically ordered, avoiding the
    # per-column factor sorts in the final CSC assembly.
    @inbounds for s in 1:ns
            f = firstcol[s]
            l = lastcol[s]
            w = l - f + 1
            E = extrows[s]
            m = length(E)
            nr = w + m

            # Zero the active frontal workspace.
            for col in 1:nr
                for row in 1:nr
                    W[row, col] = zero(T)
                end
            end

            # Row/column positions of the supernode's internal and external
            # indices within the square front.
            for idx in 1:w
                r = f + idx - 1
                rpos[r] = idx
                rmark[r] = s
            end
            for idx in 1:m
                r = E[idx]
                rpos[r] = w + idx
                rmark[r] = s
            end

            # Assemble the original entries of the front columns: internal
            # columns f..l followed by external columns E (all > l, sorted).
            # For an external column only the internal rows f..l are needed;
            # binary-search the sorted column and stop at l instead of scanning
            # the whole (possibly dense hub) column on every front.
            for cidx in 1:nr
                c = cidx <= w ? f + cidx - 1 : E[cidx - w]
                c0 = B.colptr[c]
                c1 = B.colptr[c + 1] - 1
                c0 > c1 && continue
                # lower_bound(B.rowval, f, c0, c1)
                lo = c0
                hi = c1
                while lo < hi
                    mid = (lo + hi) >>> 1
                    if B.rowval[mid] < f
                        lo = mid + 1
                    else
                        hi = mid
                    end
                end
                if B.rowval[lo] < f
                    lo = c1 + 1
                end
                if cidx > w
                    for p in lo:c1
                        r = B.rowval[p]
                        r <= l || break
                        W[rpos[r], cidx] = B.nzval[p]
                    end
                else
                    for p in lo:c1
                        r = B.rowval[p]
                        if rmark[r] == s
                            ridx = rpos[r]
                            W[ridx, cidx] = B.nzval[p]
                        end
                    end
                end
            end

            # Extend-add child contribution blocks into this square front.
            for cs in childrensuper[s]
                mc = length(extrows[cs])
                mc == 0 && continue
                Ec = extrows[cs]
                empty!(mapbuf)
                sizehint!(mapbuf, mc)
                for ii in 1:mc
                    r = Ec[ii]
                    if rmark[r] != s
                        _release_bump_buffer!()
                        return nothing
                    end
                    push!(mapbuf, rpos[r])
                end
                base_c = contrib_ptr[cs]
                for jj in 1:mc
                    pj = mapbuf[jj]
                    off = base_c + (jj - 1) * mc
                    for ii in 1:mc
                        W[mapbuf[ii], pj] += contrib_data[off + ii - 1]
                    end
                end
            end

            if !_nopivot_lu_leading!(W, nr, w, 1e-4)
                _release_bump_buffer!()
                return nothing
            end

            # Emit L directly in CSC order and advance the prebuilt U pattern
            # pointers for this supernode's rows/columns.
            for kk in 1:w
                c = f + kk - 1
                # L diagonal (unit) and below-diagonal entries.
                need = nl + (nr - kk + 1)
                if need > length(Li)
                    newcap = max(need, 2 * length(Li))
                    resize!(Li, newcap); resize!(Lx, newcap)
                end
                nl += 1
                Li[nl] = c; Lx[nl] = one(T)
                for pos in (kk + 1):nr
                    v = W[pos, kk]
                    if !iszero(v)
                        row = pos <= w ? f + pos - 1 : E[pos - w]
                        nl += 1
                        Li[nl] = row; Lx[nl] = v
                    end
                end
                lpc += 1
                Lp[lpc] = nl + 1
                # U entries in this internal column (rows arrive ascending).
                upend = Up[c + 1] - 1
                up = Ucur[c]
                for pos in 1:kk
                    r = f + pos - 1
                    if up <= upend && Ui[up] == r
                        v = W[pos, kk]
                        Ux[up] = v
                        has_zero_u |= iszero(v)
                        up += 1
                    end
                end
                Ucur[c] = up
                # U entries in trailing (external) columns.
                for epos in 1:m
                    col = E[epos]
                    up = Ucur[col]
                    if up <= Up[col + 1] - 1 && Ui[up] == c
                        v = W[kk, w + epos]
                        Ux[up] = v
                        has_zero_u |= iszero(v)
                        Ucur[col] = up + 1
                    end
                end
            end

            if m > 0
                base_s = contrib_ptr[s]
                for jj in 1:m, ii in 1:m
                    contrib_data[base_s + (jj - 1) * m + ii - 1] =
                        W[w + ii, w + jj]
                end
            end
    end

    # Every structural U position must have been emitted.
    @inbounds for j in 1:n
        if Ucur[j] != Up[j + 1]
            _release_bump_buffer!()
            return nothing
        end
    end
    if has_zero_u
        # Drop exact structural zeros while preserving CSC order.
        nz = 0
        newUp = Vector{Int}(undef, n + 1)
        newUp[1] = 1
        @inbounds for j in 1:n
            for p in Up[j]:(Up[j + 1] - 1)
                v = Ux[p]
                if !iszero(v)
                    nz += 1
                    Ui[nz] = Ui[p]
                    Ux[nz] = v
                end
            end
            newUp[j + 1] = nz + 1
        end
        resize!(Ui, nz)
        resize!(Ux, nz)
        Up = newUp
    end
    resize!(Li, nl)
    resize!(Lx, nl)
    L = SparseMatrixCSC(n, n, Lp, Li, Lx)
    U = SparseMatrixCSC(n, n, Up, Ui, Ux)
    _release_bump_buffer!()
    return LuFactor(L, U, q, iq, q, iq, R, Cs)
end
