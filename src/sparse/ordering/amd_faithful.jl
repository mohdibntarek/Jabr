# Faithful port of the SuiteSparse AMD algorithm (BSD-3-clause; see
# THIRD_PARTY_NOTICES.md). This follows amd_2.c exactly: degree-bucket
# selection, element construction, Scan 1 / Scan 2, mass elimination,
# supervariable amalgamation, degree-list restore, and assembly-tree
# postordering.
#
# Conventions (0-based node indices, EMPTY = -1, FLIP(i) = -i - 2):
#   Pe[i]    >= 0   : start of i's list in Iw (supervariable or element)
#   Pe[i]    <  -1  : i absorbed into element FLIP(Pe[i])
#   Pe[i]    == -1  : i is null (empty/dense/absorbed root)
#   Elen[i]  >= 0   : number of elements in supervariable i's list
#   Elen[i]  <  -1  : i is an element with FLIP(Elen[i]) members
#   Elen[i]  == -1  : i is non-principal
#   Nv[i]    >  0   : variables represented by principal supervariable i
#   Nv[i]    == 0   : i is non-principal
#   Nv[i]    <  0   : i is in the current pivot element (negated)

const AMD_EMPTY = -1
@inline _amd_flip(i::Int) = -i - 2
@inline _unflip(i::Int) = -i - 2   # FLIP is an involution

function _amd_faithful(
    n::Int, colptr, rowval, deg::Vector{Int}, dthresh::Float64, aggressive::Bool
)
    pe = fill(AMD_EMPTY, n)
    len = zeros(Int, n)
    elen = zeros(Int, n)
    nv = ones(Int, n)
    degree = zeros(Int, n)
    w = ones(Int, n)
    head = fill(AMD_EMPTY, n)
    next = fill(AMD_EMPTY, n)
    last = fill(AMD_EMPTY, n)

    # Workspace budget (SuiteSparse-documented ~1.2·n + 2·nnz plus margin).
    # The fixed buffer is 2× the budget so writes within a single pivot step
    # never need to grow before the garbage collection (checked at the top of
    # each step) compacts `iw` back under the budget. Managing the length with
    # `iwlen` avoids per-write push!/resize! capacity checks.
    iwbudget = 2 * length(rowval) + 4 * n
    iw = Vector{Int}(undef, 2 * iwbudget)
    iwlen = 0
    scratch = Int[]

    # ---- store adjacency of A+A' (off-diagonal, deduplicated) ----
    marked = zeros(Int, n)
    @inbounds for i in 0:(n - 1)
        pe[i + 1] = iwlen
        for c in colptr[i + 1]:(colptr[i + 2] - 1)
            j = rowval[c] - 1
            if j != i && marked[j + 1] != i + 1
                marked[j + 1] = i + 1
                iwlen += 1
                iw[iwlen] = j
            end
        end
        len[i + 1] = deg[i + 1]
        degree[i + 1] = deg[i + 1]
    end

    # ---- initialize degree lists; eliminate empty and dense rows ----
    nel = 0
    @inbounds for i in 0:(n - 1)
        d = deg[i + 1]
        if d == 0
            elen[i + 1] = _amd_flip(1)
            nel += 1
            pe[i + 1] = AMD_EMPTY
            w[i + 1] = 0
        elseif d > dthresh
            nv[i + 1] = 0
            elen[i + 1] = AMD_EMPTY
            nel += 1
            pe[i + 1] = AMD_EMPTY
        else
            inext = head[d + 1]
            if inext != AMD_EMPTY
                last[inext + 1] = i
            end
            next[i + 1] = inext
            head[d + 1] = i
        end
    end

    mindeg = 0
    wflg = 2
    lemax = 0
    newlist = Vector{Int}(undef, n)
    kept_e = Vector{Int}(undef, n)
    kept_s = Vector{Int}(undef, n)

    # ---- main loop ----
    @inbounds while nel < n
        # select pivot of minimum degree
        me = AMD_EMPTY
        for d in mindeg:(n - 1)
            me = head[d + 1]
            if me != AMD_EMPTY
                mindeg = d
                break
            end
        end
        @assert me != AMD_EMPTY "amd: no pivot"
        inext = next[me + 1]
        if inext != AMD_EMPTY
            last[inext + 1] = AMD_EMPTY
        end
        head[mindeg + 1] = inext

        elenme = elen[me + 1]
        nvpiv = nv[me + 1]
        @assert nvpiv > 0
        nel += nvpiv

        # ---- garbage collection: compact iw if it outgrew the budget ----
        if iwlen > iwbudget
            if length(scratch) < iwlen
                # The compaction overwrites scratch from index 1; clearing the
                # length and reserving the iw capacity avoids repeated growth.
                empty!(scratch)
                sizehint!(scratch, length(iw))
                resize!(scratch, iwlen)
            end
            iwlen = _amd_gc!(iw, pe, len, nv, elen, n, scratch)
            # if the live lists alone still exceed the budget (the factor fill
            # can be several × nnz), grow the buffer to ~2× the live size
            if iwlen > iwbudget
                iwbudget = 2 * iwlen # COV_EXCL_LINE
                newiw = Vector{Int}(undef, 2 * iwbudget) # COV_EXCL_LINE
                copyto!(newiw, 1, iw, 1, iwlen) # COV_EXCL_LINE
                iw = newiw # COV_EXCL_LINE
            end
        end

        # ---- construct new element ----
        nv[me + 1] = -nvpiv
        degme = 0
        nnew = 0
        slenme = len[me + 1] - elenme
        p = pe[me + 1]
        # scan elements in me's list (all still alive: absorbed elements are
        # removed from lists as they are absorbed, so no w == 0 skip is needed)
        for k1 in 0:(elenme - 1)
            e = iw[p + k1 + 1]
            for idx in (pe[e + 1]):(pe[e + 1] + len[e + 1] - 1)
                i = iw[idx + 1]
                nvi = nv[i + 1]
                elen[i + 1] >= 0 || continue  # skip elements
                if nvi > 0
                    degme += nvi
                    nv[i + 1] = -nvi
                    nnew += 1
                    newlist[nnew] = i
                    ilast = last[i + 1]
                    inext2 = next[i + 1]
                    if inext2 != AMD_EMPTY
                        last[inext2 + 1] = ilast
                    end
                    if ilast != AMD_EMPTY
                        next[ilast + 1] = inext2
                    else
                        head[degree[i + 1] + 1] = inext2
                    end
                end
            end
            # absorb element e into me
            pe[e + 1] = _amd_flip(me)
            w[e + 1] = 0
        end
        # scan supervariables in me's list
        for k2 in 0:(slenme - 1)
            i = iw[p + elenme + k2 + 1]
            elen[i + 1] >= 0 || continue  # skip elements
            nvi = nv[i + 1]
            if nvi > 0
                degme += nvi
                nv[i + 1] = -nvi
                nnew += 1
                newlist[nnew] = i
                ilast = last[i + 1]
                inext2 = next[i + 1]
                if inext2 != AMD_EMPTY
                    last[inext2 + 1] = ilast
                end
                if ilast != AMD_EMPTY
                    next[ilast + 1] = inext2
                else
                    head[degree[i + 1] + 1] = inext2
                end
            end
        end

        pme1 = iwlen
        copyto!(iw, pme1 + 1, newlist, 1, nnew)
        iwlen = pme1 + nnew
        pme2 = iwlen - 1
        degree[me + 1] = degme
        pe[me + 1] = pme1
        len[me + 1] = pme2 - pme1 + 1
        elen[me + 1] = _amd_flip(nvpiv + degme)

        # ---- Scan 1: compute W[e] - wflg = |Le \ Lme| ----
        wflg = _clear_flag(w, wflg, n)
        for ilist in 1:nnew
            i = newlist[ilist]
            eln = elen[i + 1]
            if eln > 0
                nvi = -nv[i + 1]
                wnvi = wflg - nvi
                for p2 in pe[i + 1]:(pe[i + 1] + eln - 1)
                    e = iw[p2 + 1]
                    we = w[e + 1]
                    if we >= wflg
                        we -= nvi
                    elseif we != 0
                        we = degree[e + 1] + wnvi
                    end
                    w[e + 1] = we
                end
            end
        end

        # ---- Scan 2: degree update, element absorption, mass elimination ----
        for ilist in 1:nnew
            i = newlist[ilist]
            p1 = pe[i + 1]
            p2 = p1 + elen[i + 1] - 1
            p4 = p1 + len[i + 1] - 1
            hash = 0
            dg = 0
            nke = 0
            nks = 0
            for p3 in p1:p2
                e = iw[p3 + 1]
                we = w[e + 1]
                we == 0 && continue
                dext = we - wflg
                if aggressive && dext <= 0
                    pe[e + 1] = _amd_flip(me)
                    w[e + 1] = 0
                else
                    dg += dext
                    nke += 1
                    kept_e[nke] = e
                    hash += e
                end
            end
            for p3 in (p2 + 1):p4
                j = iw[p3 + 1]
                nvj = nv[j + 1]
                if nvj > 0
                    dg += nvj
                    nks += 1
                    kept_s[nks] = j
                    hash += j
                end
            end

            if nke == 0 && nks == 0
                # mass elimination: absorb i into me
                pe[i + 1] = _amd_flip(me)
                nvi = -nv[i + 1]
                degme -= nvi
                nvpiv += nvi
                nel += nvi
                nv[i + 1] = 0
                elen[i + 1] = AMD_EMPTY
            else
                degree[i + 1] = min(degree[i + 1], dg)
                # rebuild i's list in fresh space: [me] + kept_e + kept_s
                pold = iwlen
                pe[i + 1] = pold
                ntot = 1 + nke + nks
                iw[pold + 1] = me
                copyto!(iw, pold + 2, kept_e, 1, nke)
                copyto!(iw, pold + 2 + nke, kept_s, 1, nks)
                iwlen = pold + ntot
                elen[i + 1] = nke + 1
                len[i + 1] = ntot
                if aggressive
                    h = mod(hash, n)
                    j = head[h + 1]
                    if j <= AMD_EMPTY
                        next[i + 1] = _amd_flip(j)
                        head[h + 1] = _amd_flip(i)
                    else
                        next[i + 1] = last[j + 1]
                        last[j + 1] = i
                    end
                    last[i + 1] = h
                end
            end
        end

        degree[me + 1] = degme
        lemax = max(lemax, degme)
        wflg += lemax

        # ---- supervariable detection (aggressive absorption) ----
        if aggressive
            for ilist in 1:nnew
                i = newlist[ilist]
                nv[i + 1] < 0 || continue
                h = last[i + 1]
                j = head[h + 1]
                if j == AMD_EMPTY
                    ii = AMD_EMPTY
                elseif j < AMD_EMPTY
                    ii = _unflip(j)
                    head[h + 1] = AMD_EMPTY
                else
                    ii = last[j + 1]
                    last[j + 1] = AMD_EMPTY
                end
                while ii != AMD_EMPTY && next[ii + 1] != AMD_EMPTY
                    ln = len[ii + 1]
                    eln = elen[ii + 1]
                    for p3 in (pe[ii + 1] + 1):(pe[ii + 1] + ln - 1)
                        w[iw[p3 + 1] + 1] = wflg
                    end
                    jlast = ii
                    jj = next[ii + 1]
                    while jj != AMD_EMPTY
                        ok = (len[jj + 1] == ln) && (elen[jj + 1] == eln)
                        p3 = pe[jj + 1] + 1
                        pend = pe[jj + 1] + ln - 1
                        while ok && p3 <= pend
                            w[iw[p3 + 1] + 1] == wflg || (ok = false)
                            p3 += 1
                        end
                        if ok
                            pe[jj + 1] = _amd_flip(ii)
                            nv[ii + 1] += nv[jj + 1]
                            nv[jj + 1] = 0
                            elen[jj + 1] = AMD_EMPTY
                            jj = next[jj + 1]
                            next[jlast + 1] = jj
                        else
                            jlast = jj
                            jj = next[jj + 1]
                        end
                    end
                    wflg += 1
                    ii = next[ii + 1]
                end
            end
        end

        # ---- restore degree lists ----
        p2 = pme1
        nleft = n - nel
        for ilist in 1:nnew
            i = newlist[ilist]
            nvi = -nv[i + 1]
            nvi > 0 || continue
            nv[i + 1] = nvi
            dg = degree[i + 1] + degme - nvi
            dg = min(dg, nleft - nvi)
            inext2 = head[dg + 1]
            if inext2 != AMD_EMPTY
                last[inext2 + 1] = i
            end
            next[i + 1] = inext2
            last[i + 1] = AMD_EMPTY
            head[dg + 1] = i
            mindeg = min(mindeg, dg)
            degree[i + 1] = dg
            iw[p2 + 1] = i
            p2 += 1
        end

        # ---- finalize element ----
        nv[me + 1] = nvpiv
        len[me + 1] = p2 - pme1
        if len[me + 1] == 0
            pe[me + 1] = AMD_EMPTY
            w[me + 1] = 0
        end
    end

    # ---- restore Pe and Elen (FLIP both) ----
    @inbounds for i in 0:(n - 1)
        pe[i + 1] = _amd_flip(pe[i + 1])
        elen[i + 1] = _amd_flip(elen[i + 1])
    end

    # ---- path compression: non-principal variables point to their element ----
    @inbounds for i in 0:(n - 1)
        if nv[i + 1] == 0
            j = pe[i + 1]
            j == AMD_EMPTY && continue  # dense variable
            while nv[j + 1] == 0
                j = pe[j + 1]
            end
            e = j
            j = i
            while nv[j + 1] == 0
                jnext = pe[j + 1]
                pe[j + 1] = e
                j = jnext
            end
        end
    end

    # ---- postorder the assembly tree ----
    # child lists (children inserted at front, iterating j from high to low).
    # Reuse arrays that are no longer needed after elimination to avoid extra
    # per-call allocations and zeroing.
    child = fill!(head, AMD_EMPTY)
    sibling = fill!(next, AMD_EMPTY)
    @inbounds for j in (n - 1):-1:0
        if nv[j + 1] > 0
            parent = pe[j + 1]
            if parent != AMD_EMPTY
                sibling[j + 1] = child[parent + 1]
                child[parent + 1] = j
            end
        end
    end
    # largest child last (Fsize = Elen)
    @inbounds for i in 0:(n - 1)
        if nv[i + 1] > 0 && child[i + 1] != AMD_EMPTY
            fprev = AMD_EMPTY
            maxfr = AMD_EMPTY
            bigfprev = AMD_EMPTY
            bigf = AMD_EMPTY
            f = child[i + 1]
            while f != AMD_EMPTY
                fr = elen[f + 1]
                if fr >= maxfr
                    maxfr = fr
                    bigfprev = fprev
                    bigf = f
                end
                fprev = f
                f = sibling[f + 1]
            end
            fnext = sibling[bigf + 1]
            if fnext != AMD_EMPTY
                if bigfprev == AMD_EMPTY
                    child[i + 1] = fnext
                else
                    sibling[bigfprev + 1] = fnext
                end
                sibling[bigf + 1] = AMD_EMPTY
                sibling[fprev + 1] = bigf
            end
        end
    end

    # DFS postorder (iterative), order[k] = element index
    order = last
    stack = w
    k = 0
    @inbounds for i in 0:(n - 1)
        if pe[i + 1] == AMD_EMPTY && nv[i + 1] > 0
            head = 0
            stack[head + 1] = i
            while head >= 0
                node = stack[head + 1]
                f = child[node + 1]
                if f == AMD_EMPTY
                    head -= 1
                    order[k + 1] = node
                    k += 1
                else
                    child[node + 1] = sibling[f + 1]
                    head += 1
                    stack[head + 1] = f
                end
            end
        end
    end

    # ---- compute the permutation ----
    # position of each node (every entry is assigned below, so no fill needed)
    pos = degree
    nel = 0
    @inbounds for kk in 0:(k - 1)
        e = order[kk + 1]
        pos[e + 1] = nel
        nel += nv[e + 1]
    end
    @inbounds for i in 0:(n - 1)
        if nv[i + 1] == 0
            e = pe[i + 1]
            if e != AMD_EMPTY
                pos[i + 1] = pos[e + 1]
                pos[e + 1] += 1
            else
                pos[i + 1] = nel
                nel += 1
            end
        end
    end

    perm = len
    @inbounds for i in 0:(n - 1)
        perm[pos[i + 1] + 1] = i + 1
    end
    return perm
end

function _clear_flag(w, wflg, n)
    if wflg < 2 || wflg >= typemax(Int) - n
        @inbounds for i in eachindex(w)
            w[i] != 0 && (w[i] = 1)
        end
        return 2
    end
    return wflg
end

# Compact the quotient-graph workspace in place: move every live list (a
# principal supervariable or element, i.e. `nv > 0`, that still owns a list,
# i.e. `pe >= 0`) to the front of `iw` and truncate the dead space. This is the
# garbage collection of amd_2.c; without it `iw` grows to ~12·nnz on banded
# matrices (each Scan-2 list rebuild leaks its previous list) instead of
# ~1.3·nnz. `scratch` is a caller-owned buffer of the same size so the pack does
# not allocate; a direct forward scan would overwrite as-yet-unmoved lists (the
# `pe` positions are not sorted), so the pack goes through `scratch`.
function _amd_gc!(iw, pe, len, nv, elen, n, scratch)
    live = 0
    @inbounds for i in 0:(n - 1)
        if nv[i + 1] > 0 && pe[i + 1] >= 0
            live += len[i + 1]
        end
    end
    pfree = 0
    @inbounds for i in 0:(n - 1)
        if nv[i + 1] > 0 && pe[i + 1] >= 0
            pstart = pe[i + 1]
            plen = len[i + 1]
            copyto!(scratch, pfree + 1, iw, pstart + 1, plen)
            pe[i + 1] = pfree
            pfree += plen
        end
    end
    copyto!(iw, 1, scratch, 1, live)
    return live
end
