# Divide-and-conquer real symmetric tridiagonal eigensolver.
#
# The merge and secular-equation structure follows the Cuppen / Gu-Eisenstat
# divide-and-conquer algorithm as implemented in LAPACK (xLAED1-xLAED4) and
# faer-rs (MIT), adapted to Jabr's compact-WY/reduction and dense BLAS-3 paths.

# Safeguarded Newton iteration for the root of the Cuppen secular equation.
# The equation is monotone on each pole interval, so a Newton step protected
# by the current bracket converges quadratically (Ren-Cang Li's rational
# interpolation motivation, with a simple derivative-based safeguard).
function _s_dc_secular_root(
    d::Vector{R}, z::Vector{R}, rho_recip::R, left::R, right::R, last::Bool, n::Int
) where {R<:Real}
    epsR = eps(R)
    width = right - left
    width <= zero(R) && return left, zero(R)
    halfw = width * convert(R, 0.5)
    # Evaluate f and f' at the midpoint (origin left) to pick the nearer pole.
    fmid = rho_recip
    dfmid = zero(R)
    emid = abs(rho_recip)
    @inbounds @simd for i in 1:n
        w = z[i] / ((d[i] - left) - halfw)
        fmid += z[i] * w
        dfmid += w * w
        emid += abs(z[i] * w)
    end
    # Solve in the coordinate measured away from the nearer pole: x > 0 for
    # the left origin, s > 0 for the right origin.  This keeps tiny relative
    # offsets from the pole accurate when the root lies next to it.
    use_right = !last && fmid <= zero(R)
    lo = zero(R)
    # The last interval [d_n, d_n + rho*z'z] is searched from its left end
    # over its whole width (its root may lie past the midpoint).
    hi = last ? width : halfw
    x = halfw
    f = fmid
    df = dfmid
    erretm = emid
    # Newton converges in a handful of steps; the cap leaves room for a long
    # run of bisection fallbacks in wide types (Float128 has 113 bits).
    maxit = max(100, 4 * (1 - exponent(epsR)))
    converged = false
    for iter in 1:maxit
        if iter > 1
            f = rho_recip
            df = zero(R)
            erretm = abs(rho_recip)
            if use_right
                @inbounds @simd for i in 1:n
                    w = z[i] / ((d[i] - right) + x)
                    f += z[i] * w
                    df -= w * w
                    erretm += abs(z[i] * w)
                end
            else
                @inbounds @simd for i in 1:n
                    w = z[i] / ((d[i] - left) - x)
                    f += z[i] * w
                    df += w * w
                    erretm += abs(z[i] * w)
                end
            end
        end
        # f is at its rounding floor (LAPACK dlaed4: |f| <= eps * erretm):
        # Newton steps are noise from here on.
        if isfinite(f) && abs(f) <= convert(R, 8) * epsR * erretm
            converged = true
            break
        end
        if use_right
            if f > zero(R)
                lo = x
            else
                hi = x
            end
        else
            if f < zero(R)
                lo = x
            else
                hi = x
            end
        end
        step = f / df
        x_new = x - step
        if !(lo < x_new < hi) || !isfinite(x_new)
            x_new = (lo + hi) * convert(R, 0.5)
        end
        if x_new == x ||
            abs(x_new - x) <= convert(R, 4) * epsR * max(abs(x_new), abs(x), floatmin(R))
            x = x_new
            converged = true
            break
        end
        x = x_new
    end
    converged || error("eigen: divide-and-conquer secular equation did not converge")
    return use_right ? (right, -x) : (left, x)
end

function _s_dc_merge!(
    d::Vector{R},
    e::Vector{R},
    U0::Matrix{R},
    U1::Matrix{R},
    n1::Int,
    n2::Int,
    threads::Integer,
    ws,
) where {R<:Real}
    n = n1 + n2
    rho = e[n1]
    # z = sqrt(1/2) * [last row of U0; (rho >= 0 ? +1 : -1) * first row of U1]
    z = Vector{R}(undef, n)
    invsqrt2 = sqrt(convert(R, 0.5))
    @inbounds for j in 1:n1
        z[j] = U0[n1, j] * invsqrt2
    end
    sgn = rho < zero(R) ? -one(R) : one(R)
    @inbounds for j in 1:n2
        z[n1 + j] = U1[1, j] * (sgn * invsqrt2)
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
    permuted_diag = Vector{R}(undef, n)
    permuted_z = Vector{R}(undef, n)
    @inbounds for p in 1:n
        q = pl_before[p]
        permuted_diag[p] = d[q]
        permuted_z[p] = z[q]
    end
    dmax = zero(R)
    zmax = zero(R)
    @inbounds for p in 1:n
        dmax = max(dmax, abs(permuted_diag[p]))
        zmax = max(zmax, abs(permuted_z[p]))
    end
    tol = convert(R, 8) * eps(R) * max(dmax, zmax)
    Uout = Matrix{R}(undef, n, n)
    if rho * zmax <= tol
        # Rank-one coupling vanishes: just merge the two eigenbases.
        fill!(Uout, zero(R))
        @inbounds for jj in 1:n1, ii in 1:n1
            Uout[ii, jj] = U0[ii, jj]
        end
        @inbounds for jj in 1:n2, ii in 1:n2
            Uout[n1 + ii, n1 + jj] = U1[ii, jj]
        end
        # Permute columns according to pl_before.
        tmp = Matrix{R}(undef, n, n)
        @inbounds for jj in 1:n
            q = pl_before[jj]
            for ii in 1:n
                tmp[ii, jj] = Uout[ii, q]
            end
        end
        copyto!(Uout, tmp)
        @inbounds for p in 1:n
            d[p] = permuted_diag[p]
            e[p] = zero(R)
        end
        return Uout
    end

    @inbounds for p in 1:n
        if abs(rho * permuted_z[p]) <= tol
            permuted_z[p] = zero(R)
        end
    end

    run_info = Vector{Int}(undef, n)
    householder = Vector{R}(undef, n)
    htau = Vector{R}(undef, n)
    applied_hh = false
    idx = 1
    while idx <= n
        run_len = 1
        d_prev = permuted_diag[idx]
        while idx + run_len <= n && permuted_diag[idx + run_len] - d_prev <= tol
            permuted_diag[idx + run_len] = d_prev
            run_len += 1
        end
        for q in idx:(idx + run_len - 1)
            run_info[q] = run_len
        end
        if run_len > 1
            applied_hh = true
            w = Vector{R}(undef, run_len)
            @inbounds for q in 1:run_len
                w[q] = permuted_z[idx + run_len - q]
            end
            beta, tau = _s_larfg!(pointer(w), run_len)
            @inbounds for q in idx:(idx + run_len - 1)
                permuted_z[q] = zero(R)
            end
            permuted_z[idx + run_len - 1] = beta
            # Store reflector in original row order (unit entry at the end).
            @inbounds for q in 1:run_len
                householder[idx + q - 1] = w[run_len + 1 - q]
            end
            htau[idx] = tau
        end
        idx += run_len
    end

    pl_after = Vector{Int}(undef, n)
    pr = Vector{Int}(undef, n)
    d_deflated = Vector{R}(undef, n)
    writer_def = 0
    writer_non = 0
    @inbounds for reader in 1:n
        zv = permuted_z[reader]
        dv = permuted_diag[reader]
        if zv == zero(R)
            writer_def += 1
            d_deflated[writer_def] = dv
            pr[writer_def] = reader
        else
            writer_non += 1
            permuted_z[writer_non] = zv
            permuted_diag[writer_non] = dv
            pl_after[writer_non] = reader
        end
    end
    non_def = writer_non
    deflated = writer_def
    @inbounds for q in 1:deflated
        permuted_diag[non_def + q] = d_deflated[q]
        pl_after[non_def + q] = pr[q]
    end

    mus = Vector{R}(undef, n)
    shifts = Vector{R}(undef, n)
    rho_recip = inv(rho)
    if non_def > 0
        z2 = zero(R)
        @inbounds for q in 1:non_def
            z2 += permuted_z[q] * permuted_z[q]
        end
        @inbounds for q in 1:non_def
            left = permuted_diag[q]
            islast = q == non_def
            right = islast ? left + rho * z2 : permuted_diag[q + 1]
            sh, mu = _s_dc_secular_root(
                permuted_diag, permuted_z, rho_recip, left, right, islast, non_def
            )
            shifts[q] = sh
            mus[q] = mu
        end
    end
    @inbounds for q in (non_def + 1):n
        shifts[q] = zero(R)
        mus[q] = permuted_diag[q]
    end

    # Perturb the rank-one vector so the computed eigenvalues are exact roots.
    @inbounds for q in 1:non_def
        di = permuted_diag[q]
        mu_i = mus[q]
        sh_i = shifts[q]
        prod = mu_i + (sh_i - di)
        for kk in 1:non_def
            kk == q && continue
            dk = permuted_diag[kk]
            numerator = mus[kk] + (shifts[kk] - di)
            denominator = dk - di
            prod *= numerator / denominator
        end
        pval = sqrt(abs(prod))
        zi = permuted_z[q]
        permuted_z[q] = zi < zero(R) ? -pval : pval
    end

    eigenvals = Vector{R}(undef, n)
    @inbounds for q in 1:n
        eigenvals[q] = mus[q] + shifts[q]
    end
    perm = sortperm(eigenvals)
    @inbounds for q in 1:n
        pr[q] = perm[q]
    end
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
                repaired_u[pl_after[q], jj] =
                    permuted_z[q] / ((permuted_diag[q] - shift_j) - mu_j)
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
                        dotv += householder[idx + q - 1] * repaired_u[idx + q - 1, jj]
                    end
                    c = tau * dotv
                    iszero(c) && continue
                    for q in 1:run_len
                        repaired_u[idx + q - 1, jj] -= c * householder[idx + q - 1]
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

    # Multiply block-diagonal child eigenvectors by the repaired transform.
    tmpU = Matrix{R}(undef, n, n)
    gemm!(
        view(tmpU, 1:n1, :),
        U0,
        view(repaired_u, 1:n1, :),
        one(R),
        zero(R);
        threads=threads,
        ws=ws,
    )
    gemm!(
        view(tmpU, (n1 + 1):n, :),
        U1,
        view(repaired_u, (n1 + 1):n, :),
        one(R),
        zero(R);
        threads=threads,
        ws=ws,
    )
    @inbounds for q in 1:n
        d[q] = mus[pr[q]] + shifts[pr[q]]
        e[q] = zero(R)
    end
    return tmpU
end

function _s_tridiag_dc_rec(
    d::Vector{R}, e::Vector{R}, threads::Integer, ws; threshold::Int=64
) where {R<:Real}
    n = length(d)
    if n <= threshold
        U = Matrix{R}(undef, n, n)
        _s_tridiag_qr!(d, e, U)
        return U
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
    U0 = _s_tridiag_dc_rec(d0, e0, threads, ws; threshold=threshold)
    U1 = _s_tridiag_dc_rec(d1, e1, threads, ws; threshold=threshold)
    d[1:n1] .= d0
    d[(n1 + 1):n] .= d1
    fill!(e, zero(R))
    e[n1] = rho
    return _s_dc_merge!(d, e, U0, U1, n1, n2, threads, ws)
end

# Float16 runs divide-and-conquer in Float32: the merge's secular vector
# entries z / (d - lambda) reach a few hundred, and squaring them for the
# column norms overflows Float16 (zeroing whole eigenvector columns).
function _s_tridiag_dc!(
    d::Vector{Float16},
    e::Vector{Float16},
    U::Matrix{Float16};
    threads::Integer=1,
    ws=nothing,
)
    dw = Float32.(d)
    ew = Float32.(e)
    Uw = Matrix{Float32}(undef, size(U)...)
    _s_tridiag_dc!(dw, ew, Uw; threads=threads, ws=nothing)
    d .= Float16.(dw)
    e .= Float16.(ew)
    U .= Float16.(Uw)
    return nothing
end

function _s_tridiag_dc!(
    d::Vector{R}, e::Vector{R}, U::Matrix{R}; threads::Integer=1, ws=nothing
) where {R<:AbstractFloat}
    n = length(d)
    if n <= 1
        fill!(U, zero(R))
        n == 1 && (U[1, 1] = one(R))
        return nothing
    end
    maxv = zero(R)
    @inbounds for i in 1:n
        maxv = max(maxv, abs(d[i]))
        maxv = max(maxv, abs(e[i]))
    end
    if maxv == zero(R)
        # Zero tridiagonal: eigenvalues are all zero, eigenvectors identity.
        fill!(U, zero(R))
        @inbounds for i in 1:n
            U[i, i] = one(R)
        end
        return nothing
    end
    maxv = _s_rescale_tridiag!(d, e, maxv)
    d2 = copy(d)
    e2 = copy(e)
    U2 = _s_tridiag_dc_rec(d2, e2, threads, ws)
    copyto!(d, d2)
    copyto!(e, e2)
    copyto!(U, U2)
    @inbounds for i in 1:n
        d[i] *= maxv
        e[i] *= maxv
    end
    return nothing
end
