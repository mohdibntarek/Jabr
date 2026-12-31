# Eigenvalues-only divide-and-conquer.  Only the first and last rows of each
# child eigenvector matrix are propagated; this avoids the dense merge GEMMs
# while retaining the same secular-equation accuracy as the full solver.

function _s_dc_merge_values!(
    d::Vector{R},
    e::Vector{R},
    first0::Vector{R},
    last0::Vector{R},
    first1::Vector{R},
    last1::Vector{R},
    n1::Int,
    n2::Int,
) where {R<:Real}
    n = n1 + n2
    rho = e[n1]
    z = Vector{R}(undef, n)
    invsqrt2 = sqrt(convert(R, 0.5))
    @inbounds for j in 1:n1
        z[j] = last0[j] * invsqrt2
    end
    sgn = rho < zero(R) ? -one(R) : one(R)
    @inbounds for j in 1:n2
        z[n1 + j] = first1[j] * (sgn * invsqrt2)
    end
    rho = abs(rho * 2)

    pl_before = Vector{Int}(undef, n)
    i = 1
    j = 1
    @inbounds for p in 1:n
        if i > n1
            pl_before[p] = n1 + j
            j += 1
        elseif j > n2 || d[i] < d[n1 + j]
            pl_before[p] = i
            i += 1
        else
            pl_before[p] = n1 + j
            j += 1
        end
    end
    pd = Vector{R}(undef, n)
    pz = Vector{R}(undef, n)
    @inbounds for p in 1:n
        q = pl_before[p]
        pd[p] = d[q]
        pz[p] = z[q]
    end
    dmax = zero(R)
    zmax = zero(R)
    @inbounds for p in 1:n
        dmax = max(dmax, abs(pd[p]))
        zmax = max(zmax, abs(pz[p]))
    end
    tol = convert(R, 8) * eps(R) * max(dmax, zmax)
    first_new = Vector{R}(undef, n)
    last_new = Vector{R}(undef, n)
    if rho * zmax <= tol
        @inbounds for p in 1:n
            q = pl_before[p]
            first_new[p] = q <= n1 ? first0[q] : zero(R)
            last_new[p] = q > n1 ? last1[q - n1] : zero(R)
            d[p] = pd[p]
            e[p] = zero(R)
        end
        return first_new, last_new
    end

    @inbounds for p in 1:n
        if abs(rho * pz[p]) <= tol
            pz[p] = zero(R)
        end
    end
    run_info = Vector{Int}(undef, n)
    hh = Vector{R}(undef, n)
    htau = Vector{R}(undef, n)
    applied_hh = false
    idx = 1
    while idx <= n
        run_len = 1
        d_prev = pd[idx]
        while idx + run_len <= n && pd[idx + run_len] - d_prev <= tol
            pd[idx + run_len] = d_prev
            run_len += 1
        end
        for q in idx:(idx + run_len - 1)
            run_info[q] = run_len
        end
        if run_len > 1
            applied_hh = true
            w = Vector{R}(undef, run_len)
            @inbounds for q in 1:run_len
                w[q] = pz[idx + run_len - q]
            end
            beta, tau = _s_larfg!(pointer(w), run_len)
            @inbounds for q in idx:(idx + run_len - 1)
                pz[q] = zero(R)
            end
            pz[idx + run_len - 1] = beta
            @inbounds for q in 1:run_len
                hh[idx + q - 1] = w[run_len + 1 - q]
            end
            htau[idx] = tau
        end
        idx += run_len
    end

    pl_after = Vector{Int}(undef, n)
    pr = Vector{Int}(undef, n)
    ddefl = Vector{R}(undef, n)
    wdef = 0
    wnon = 0
    @inbounds for reader in 1:n
        zv = pz[reader]
        dv = pd[reader]
        if zv == zero(R)
            wdef += 1
            ddefl[wdef] = dv
            pr[wdef] = reader
        else
            wnon += 1
            pz[wnon] = zv
            pd[wnon] = dv
            pl_after[wnon] = reader
        end
    end
    non_def = wnon
    deflated = wdef
    @inbounds for q in 1:deflated
        pd[non_def + q] = ddefl[q]
        pl_after[non_def + q] = pr[q]
    end
    mus = Vector{R}(undef, n)
    shifts = Vector{R}(undef, n)
    if non_def > 0
        rho_recip = inv(rho)
        z2 = zero(R)
        @inbounds for q in 1:non_def
            z2 += pz[q] * pz[q]
        end
        @inbounds for q in 1:non_def
            left = pd[q]
            islast = q == non_def
            right = islast ? left + rho * z2 : pd[q + 1]
            sh, mu = _s_dc_secular_root(pd, pz, rho_recip, left, right, islast, non_def)
            shifts[q] = sh
            mus[q] = mu
        end
    end
    @inbounds for q in (non_def + 1):n
        shifts[q] = zero(R)
        mus[q] = pd[q]
    end
    @inbounds for q in 1:non_def
        di = pd[q]
        prod = mus[q] + (shifts[q] - di)
        for kk in 1:non_def
            kk == q && continue
            prod *= (mus[kk] + (shifts[kk] - di)) / (pd[kk] - di)
        end
        pval = sqrt(abs(prod))
        pz[q] = pz[q] < zero(R) ? -pval : pval
    end
    eigenvals = Vector{R}(undef, n)
    @inbounds for q in 1:n
        eigenvals[q] = mus[q] + shifts[q]
        pr[q] = q
    end
    perm = sortperm(eigenvals)
    pr .= perm
    if !applied_hh
        @inbounds for q in 1:n
            pl_after[q] = pl_before[pl_after[q]]
        end
    end
    repaired_u = zeros(R, n, n)
    @inbounds for jj in 1:n
        pj = pr[jj]
        if pj > non_def
            repaired_u[pl_after[pj], jj] = one(R)
        else
            mu_j = mus[pj]
            shift_j = shifts[pj]
            for q in 1:non_def
                repaired_u[pl_after[q], jj] = pz[q] / ((pd[q] - shift_j) - mu_j)
            end
            for q in (non_def + 1):(non_def + deflated)
                repaired_u[pl_after[q], jj] = zero(R)
            end
            nrm2 = zero(R)
            for q in 1:n
                v = repaired_u[q, jj]
                nrm2 += v * v
            end
            nrm = sqrt(nrm2)
            if !iszero(nrm)
                invn = inv(nrm)
                for q in 1:n
                    repaired_u[q, jj] *= invn
                end
            end
        end
    end
    if applied_hh
        idx = 1
        while idx <= n
            run_len = run_info[idx]
            if run_len > 1
                tau = htau[idx]
                for jj in 1:n
                    dotv = zero(R)
                    for q in 1:run_len
                        dotv += hh[idx + q - 1] * repaired_u[idx + q - 1, jj]
                    end
                    c = tau * dotv
                    iszero(c) && continue
                    for q in 1:run_len
                        repaired_u[idx + q - 1, jj] -= c * hh[idx + q - 1]
                    end
                end
            end
            idx += run_len
        end
        tmp = Matrix{R}(undef, n, n)
        @inbounds for jj in 1:n, ii in 1:n
            tmp[pl_before[ii], jj] = repaired_u[ii, jj]
        end
        repaired_u = tmp
    end
    @inbounds for jj in 1:n
        sfirst = zero(R)
        slast = zero(R)
        for ii in 1:n1
            sfirst += first0[ii] * repaired_u[ii, jj]
        end
        for ii in 1:n2
            slast += last1[ii] * repaired_u[n1 + ii, jj]
        end
        first_new[jj] = sfirst
        last_new[jj] = slast
    end
    @inbounds for q in 1:n
        d[q] = mus[pr[q]] + shifts[pr[q]]
        e[q] = zero(R)
    end
    return first_new, last_new
end

function _s_tridiag_dc_values_rec(
    d::Vector{R}, e::Vector{R}; threshold::Int=64
) where {R<:Real}
    n = length(d)
    if n <= threshold
        U = Matrix{R}(undef, n, n)
        _s_tridiag_qr!(d, e, U)
        first = Vector{R}(undef, n)
        last = Vector{R}(undef, n)
        @inbounds for j in 1:n
            first[j] = U[1, j]
            last[j] = U[n, j]
        end
        return first, last
    end
    n1 = n ÷ 2
    n2 = n - n1
    rho = e[n1]
    d0 = d[1:n1]
    d1 = d[(n1 + 1):n]
    e0 = zeros(R, n1)
    e1 = zeros(R, n2)
    if n1 > 1
        e0[1:(n1 - 1)] .= e[1:(n1 - 1)]
    end
    if n2 > 1
        e1[1:(n2 - 1)] .= e[(n1 + 1):(n - 1)]
    end
    d0[n1] -= abs(rho)
    d1[1] -= abs(rho)
    first0, last0 = _s_tridiag_dc_values_rec(d0, e0; threshold=threshold)
    first1, last1 = _s_tridiag_dc_values_rec(d1, e1; threshold=threshold)
    d[1:n1] .= d0
    d[(n1 + 1):n] .= d1
    fill!(e, zero(R))
    e[n1] = rho
    first_new, last_new = _s_dc_merge_values!(d, e, first0, last0, first1, last1, n1, n2)
    return first_new, last_new
end

# Float16 runs in Float32 (see `_s_tridiag_dc!`: Float16 merges overflow).
function _s_tridiag_dc_values!(d::Vector{Float16}, e::Vector{Float16})
    dw = Float32.(d)
    ew = Float32.(e)
    _s_tridiag_dc_values!(dw, ew)
    d .= Float16.(dw)
    e .= Float16.(ew)
    return nothing
end

function _s_tridiag_dc_values!(d::Vector{R}, e::Vector{R}) where {R<:AbstractFloat}
    n = length(d)
    n <= 1 && return nothing
    maxv = zero(R)
    @inbounds for i in 1:n
        maxv = max(maxv, abs(d[i]))
        maxv = max(maxv, abs(e[i]))
    end
    maxv == zero(R) && return nothing
    invm = inv(maxv)
    @inbounds for i in 1:n
        d[i] *= invm
        e[i] *= invm
    end
    d2 = copy(d)
    e2 = copy(e)
    _s_tridiag_dc_values_rec(d2, e2)
    copyto!(d, d2)
    copyto!(e, e2)
    @inbounds for i in 1:n
        d[i] *= maxv
        e[i] *= maxv
    end
    return nothing
end
