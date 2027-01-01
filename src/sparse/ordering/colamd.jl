# Column Approximate Minimum Degree (COLAMD) ordering for QR.
#
# Direct matrix-based COLAMD (Davis, Gilbert, Larimore & Ng 2004, ACM TOMS
# 30(3)): approximate minimum degree on the column-intersection graph of A is
# performed without ever forming that graph. Each original row is kept as a
# hyperedge (element) over its columns; eliminating a pivot column merges the
# elements containing it into one new element, and a column's approximate
# degree is the size of the union of its elements' neighborhoods with the
# overlap between kept elements and the newly formed element removed. The
# overlap correction is the same quotient-graph idea as AMD (Amestoy, Davis &
# Duff 1996) and avoids the double counting that a naive sum of element sizes
# produces. The final ordering is postordered on the column elimination tree of
# AᴴA (Liu 1990).

"""
    colamd(A; dense = 10.0) -> perm

Column ordering for sparse QR / LU (`A[:,perm]`): direct matrix-based COLAMD
approximate minimum degree on the column intersection graph of `A` (the
pattern of `AᴴA`), without building that graph. Reduces the fill in the `R`
factor of the QR factorization. `dense` is the dense-row threshold: rows with
more than `max(16, dense·√n)` entries are ignored by the ordering (`dense < 0`
keeps every row). There is a single algorithm variant (no aggressive-absorption
switch, unlike `amd`).
"""
function colamd(A::SparseMatrixCSC; dense::Real=10.0)
    A = _csc_form(A)
    isnan(dense) && throw(ArgumentError("colamd: dense must not be NaN"))
    tag = (:colamd, Float64(dense))
    hit = _cache_get(_COLAMD_CACHE, A, tag)
    hit !== nothing && return copy(hit::Vector{Int})
    val = _colamd_uncached(A; dense=dense)
    _cache_put!(_COLAMD_CACHE, A, tag, val)
    return val
end

function _colamd_uncached(A::SparseMatrixCSC; dense::Real=10.0)
    n = A.n
    nat = collect(1:n)

    # If the natural order already has low fill (R holds at most twice the
    # entries of A), an approximate-minimum-degree pass can do little good and —
    # on structured matrices (banded/tridiagonal) — frequently does substantial
    # harm (reordering may reverse the order and blow up fill). Skip it in that
    # case. `_qr_natural_fill` uses the fast etree symbolic reach.
    if n == 0 || _qr_narrow_banded(A)
        return nat
    end
    natfill = _qr_natural_fill(A)
    natfill <= 2 * length(A.nzval) + n && return nat

    p = _colamd_direct(A; dense=dense)
    # Keep the natural ordering if its exact R-factor fill is no worse, so
    # `colamd` never degrades a well-ordered matrix. Evaluated directly on the
    # permuted column order without materializing A[:, p].
    pfill = _qr_natural_fill_perm(A, p)
    return pfill < natfill ? p : nat
end

# Direct matrix-based approximate minimum degree over the row-hypergraph of A.
# Returns a permutation suitable for column reordering of A.
function _colamd_direct(A::SparseMatrixCSC; dense::Real=10.0)
    m, n = A.m, A.n
    isnan(dense) && throw(ArgumentError("colamd: dense must not be NaN"))
    # (`dense = Inf`, or a threshold beyond `Int`, keeps every row.)
    t = dense * sqrt(n)
    dthresh = dense < 0 || !(t < typemax(Int)) ? typemax(Int) : max(16, ceil(Int, t))
    cp = A.colptr
    rv = A.rowval

    # Row -> sorted column incidence (row-compressed incidence of A), built without forming AᴴA.
    rcount = zeros(Int, m)
    @inbounds for j in 1:n, p in cp[j]:(cp[j + 1] - 1)
        rcount[rv[p]] += 1
    end
    rptr = zeros(Int, m + 1)
    rptr[1] = 1
    @inbounds for r in 1:m
        rptr[r + 1] = rptr[r] + rcount[r]
    end
    rcols = Vector{Int}(undef, rptr[m + 1] - 1)
    rfill = copy(rptr)
    @inbounds for j in 1:n, p in cp[j]:(cp[j + 1] - 1)
        r = rv[p]
        rcols[rfill[r]] = j
        rfill[r] += 1
    end

    # Elements: each row with at least two columns is an initial clique
    # (hyperedge). Rows with one entry contribute only the diagonal and are
    # ignored. Column->element lists live in a flat fixed-capacity array
    # (`cptr`/`cdata`/`clen`); active column element counts never exceed their
    # initial row-incidence counts, so no reallocation is needed.
    elem_cols = Vector{Vector{Int32}}()
    sizehint!(elem_cols, m + n)
    buf_pool = Vector{Vector{Int32}}()
    deg = zeros(Int, n)
    ninc = zeros(Int, n)
    @inbounds for r in 1:m
        rcount[r] < 2 && continue
        rcount[r] > dthresh && continue
        for p in rptr[r]:(rptr[r + 1] - 1)
            ninc[rcols[p]] += 1
        end
    end
    cptr = Vector{Int}(undef, n + 1)
    cptr[1] = 1
    @inbounds for c in 1:n
        cptr[c + 1] = cptr[c] + ninc[c] + 1
    end
    cdata = Vector{Int32}(undef, cptr[n + 1] - 1)
    clen = zeros(Int, n)
    @inbounds for r in 1:m
        cnt = rcount[r]
        (cnt < 2 || cnt > dthresh) && continue
        cols = Vector{Int32}(view(rcols, rptr[r]:(rptr[r + 1] - 1)))
        push!(elem_cols, cols)
        eid = Int32(length(elem_cols))
        for c32 in cols
            c = Int(c32)
            pos = cptr[c] + clen[c]
            cdata[pos] = eid
            clen[c] += 1
            deg[c] += cnt - 1
        end
    end
    # elem_len[e] == 0 marks an absorbed/inactive element; otherwise it is
    # the element's member count (kept current when elements are created).
    elem_len = Vector{Int32}(undef, length(elem_cols))
    @inbounds for e in 1:length(elem_cols)
        elem_len[e] = Int32(length(elem_cols[e]))
    end
    estamp = zeros(Int, length(elem_cols))
    inter = zeros(Int, length(elem_cols))

    # Bucketed doubly-linked lists of active columns by approximate degree.
    maxdeg = n
    head = zeros(Int, maxdeg + 1)
    nxt = zeros(Int, n)
    prv = zeros(Int, n)
    indeg = zeros(Int, n)
    @inbounds for c in 1:n
        d = min(deg[c], maxdeg)
        indeg[c] = d
        h = head[d + 1]
        nxt[c] = h
        h != 0 && (prv[h] = c)
        head[d + 1] = c
    end
    active_col = fill(true, n)
    mindeg = 0
    perm = Int[]
    sizehint!(perm, n)

    # Scratch for the hyperedge merge and overlap-corrected degree update.
    stamp = zeros(Int, n)
    st = 0
    cst = 0
    members = Int32[]

    @inbounds while length(perm) < n
        while mindeg <= maxdeg && head[mindeg + 1] == 0
            mindeg += 1
        end
        mindeg > maxdeg && break
        p = head[mindeg + 1]
        nx = nxt[p]
        head[mindeg + 1] = nx
        nx != 0 && (prv[nx] = 0)
        active_col[p] = false
        push!(perm, p)

        # Merge all active elements containing the pivot column into one new
        # element E = union(members) \ {p}.
        st += 1
        empty!(members)
        pbase = cptr[p]
        plen = clen[p]
        for pi in 0:(plen - 1)
            e32 = cdata[pbase + pi]
            e = Int(e32)
            elem_len[e] == 0 && continue
            ee = elem_cols[e]
            elem_len[e] = Int32(0)
            ei = 1
            elen = length(ee)
            while ei <= elen
                c32 = ee[ei]
                c = Int(c32)
                if c != p && active_col[c] && stamp[c] != st
                    stamp[c] = st
                    push!(members, c32)
                end
                ei += 1
            end
            empty!(ee)
            push!(buf_pool, ee)
        end
        clen[p] = 0
        nm = length(members)
        nm == 0 && continue

        if nm >= 2
            buf = pop!(buf_pool)
            append!(buf, members)
            push!(elem_cols, buf)
            ne = length(elem_cols)
            push!(elem_len, Int32(nm))
            push!(estamp, 0)
            push!(inter, 0)

            # Compact each member column's element list (dropping dead
            # elements) and accumulate |e ∩ E| directly per surviving element:
            # every member c in E that lists e contributes one intersection
            # entry, avoiding a separate full scan of each surviving element.
            cst += 1
            nmem = length(members)
            for mi in 1:nmem
                c = Int(members[mi])
                base = cptr[c]
                len = clen[c]
                w = 0
                li = 0
                while li < len
                    e32 = cdata[base + li]
                    e = Int(e32)
                    if elem_len[e] != 0
                        cdata[base + w] = e32
                        w += 1
                        if estamp[e] != cst
                            estamp[e] = cst
                            inter[e] = 1
                        else
                            inter[e] += 1
                        end
                    end
                    li += 1
                end
                clen[c] = w
            end

            # Recompute the approximate degree of each member column:
            #   |E \ {c}| + sum over kept elements e∋c of (|e| - |e ∩ E|).
            ne32 = Int32(ne)
            for mi in 1:nmem
                c = Int(members[mi])
                base = cptr[c]
                cl = clen[c]
                cdata[base + cl] = ne32
                clen[c] = cl + 1
                active_col[c] || continue
                # unlink c from its old degree bucket
                d = indeg[c]
                pc = prv[c]
                xc = nxt[c]
                if pc != 0
                    nxt[pc] = xc
                else
                    head[d + 1] = xc
                end
                xc != 0 && (prv[xc] = pc)
                prv[c] = 0
                nxt[c] = 0

                nd = nm - 1
                ei = 0
                while ei < cl
                    e = Int(cdata[base + ei])
                    nd += Int(elem_len[e]) - inter[e]
                    ei += 1
                end
                nd = nd < 0 ? 0 : min(nd, maxdeg)
                indeg[c] = nd
                h = head[nd + 1]
                nxt[c] = h
                h != 0 && (prv[h] = c)
                head[nd + 1] = c
                nd < mindeg && (mindeg = nd)
            end
        else
            c = Int(members[1])
            active_col[c] || continue
            # unlink c
            d = indeg[c]
            pc = prv[c]
            xc = nxt[c]
            if pc != 0
                nxt[pc] = xc
            else
                head[d + 1] = xc
            end
            xc != 0 && (prv[xc] = pc)
            prv[c] = 0
            nxt[c] = 0
            nd = 0
            base = cptr[c]
            len = clen[c]
            w = 0
            li = 0
            while li < len
                e32 = cdata[base + li]
                e = Int(e32)
                if elem_len[e] != 0
                    cdata[base + w] = e32
                    w += 1
                    nd += Int(elem_len[e]) - 1
                end
                li += 1
            end
            clen[c] = w
            nd = nd < 0 ? 0 : min(nd, maxdeg)
            indeg[c] = nd
            h = head[nd + 1]
            nxt[c] = h
            h != 0 && (prv[h] = c)
            head[nd + 1] = c
            nd < mindeg && (mindeg = nd)
        end
    end

    if length(perm) < n
        for c in 1:n
            active_col[c] && push!(perm, c)
        end
    end

    # Postorder the elimination tree of AᴴA in this ordering (fill-invariant,
    # better locality/assembly-tree shape for the numeric factorization).
    parent = _etree_ata_perm(A, perm)
    post = postorder(parent)
    return perm[post]
end

# Cheap O(nnz) narrow-band test: only genuinely tiny-bandwidth patterns
# (tridiagonal/pentadiagonal-like, b <= 2) are guaranteed to have natural R fill
# far below 2·nnz. The previous `b² <= n` rule also fired on every 2-D grid
# (b = √n) and wrongly skipped COLAMD, leaving R fill ~20× too large.
function _qr_narrow_banded(A::SparseMatrixCSC)
    n = A.n
    bw = 0
    @inbounds for j in 1:n
        for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            d = A.rowval[p] - j
            a = d < 0 ? -d : d
            a > bw && (bw = a)
        end
    end
    return bw <= 2
end
