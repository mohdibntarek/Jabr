# Native blocked dense factorizations (Cholesky, LU, QR).
#
# These reimplement the right-looking Level-3 BLAS blocked algorithms of LAPACK
# (potrf / getrf / geqrf) directly on top of BLAS-3 primitives (gemm / trsm /
# syrk / herk / trmm), so the dense factorizations no longer require the LAPACK
# library. The algorithms follow the standard blocked formulations from the
# literature: Golub & Van Loan, "Matrix Computations", 4th ed. — §4.2 (Cholesky),
# §3.4.5 (blocked LU with partial pivoting), §5.2 (compact-WY Householder QR).
# The LU panel is factored with Gustavson's recursive right-looking LU (Toledo,
# "A Survey of Out-of-Core Algorithms in Numerical Linear Algebra", §5) so the
# panel update is Level-3 (`gemm`) rather than memory-bound Level-2 (`ger`).
# LAPACK (BSD-3-Clause) was used as a permissive reference for the exact block
# loop structure; see THIRD_PARTY_NOTICES.md.

const _NB_CHOL = 64
const _NB_LU = 128
const _NB_QR = 32

# ---------------------------------------------------------------------------
# Cholesky (potrf): right-looking, Level-3 BLAS
# ---------------------------------------------------------------------------

"""
    _lapack_chol_lower!(A, check)

Host LAPACK `potrf!('L', A)` for strided BlasFloat inputs.  Only called when
the effective dense (or BLAS, for dense-front diagonal blocks) backend selects
host LAPACK.
"""
function _lapack_chol_lower!(A::AbstractMatrix{T}, check::Bool) where {T}
    if _use_host_blas(T) && A isa StridedMatrix{T} && stride(A, 1) == 1
        _, info = LinearAlgebra.LAPACK.potrf!('L', A)
        if check && info > 0
            throw(PosDefException(info))
        end
        return A
    end
    return _generic_chol_lower!(A, check)
end

function _blocked_chol_lower!(A::AbstractMatrix{T}, bs::Int, check::Bool) where {T}
    n = size(A, 1)
    backend = _effective_dense_backend(T)
    if backend === :lapack &&
        _use_host_blas(T) &&
        n > _BLAS_MIN &&
        A isa StridedMatrix{T} &&
        stride(A, 1) == 1
        _, info = LinearAlgebra.LAPACK.potrf!('L', A)
        if check && info > 0
            throw(PosDefException(info))
        end
        return A
    end
    return _generic_chol_lower!(A, check)
end

# ---------------------------------------------------------------------------
# LU (getrf): right-looking, Level-3 BLAS, partial pivoting
# ---------------------------------------------------------------------------
#
# The panel is factored with Gustavson's *recursive* right-looking LU (Toledo,
# "A Survey of Out-of-Core Algorithms in Numerical Linear Algebra", §5), which
# is what makes the panel factorization itself Level-3: instead of the O(nb)
# Level-2 `dgetf2` rank-1 updates, the panel is recursively split and the
# trailing update inside the panel is a `gemm`. This avoids the memory-bound
# ger bottleneck that otherwise dominates the dense LU for block sizes ≥ 32.

# Unblocked LU (`dgetf2`) of the panel `A[r0:r0+m-1, c0:c0+n-1]`, partial
# pivoting over rows `r0..r0+m-1`. `ipiv[c]` is written with the (global) row
# swapped with row `c`, for `c = c0..c0+n-1`.
function _unblocked_lu_panel!(
    A::AbstractMatrix{T}, ipiv::Vector{Int}, r0::Int, c0::Int, m::Int, n::Int
) where {T}
    @inbounds for j in 0:(min(m, n) - 1)
        gj = c0 + j
        p = j + 1
        amax = abs(A[r0 + j, gj])
        for i in (j + 2):m
            a = abs(A[r0 + i - 1, gj])
            if a > amax
                amax = a
                p = i
            end
        end
        ipiv[gj] = r0 + p - 1
        if !iszero(A[r0 + p - 1, gj])
            if p != j + 1
                for c in 0:(n - 1)
                    A[r0 + j, c0 + c], A[r0 + p - 1, c0 + c] = A[r0 + p - 1, c0 + c],
                    A[r0 + j, c0 + c]
                end
            end
            if j + 1 < m
                dinv = inv(A[r0 + j, gj])
                for i in (j + 2):m
                    A[r0 + i - 1, gj] *= dinv
                end
            end
        end
        if j + 1 < min(m, n)
            # rank-1 update (ger)
            _smul!(
                view(A, (r0 + j + 1):(r0 + m - 1), (c0 + j + 1):(c0 + n - 1)),
                view(A, (r0 + j + 1):(r0 + m - 1), gj:gj),
                view(A, (r0 + j):(r0 + j), (c0 + j + 1):(c0 + n - 1)),
                -one(T),
                one(T),
            )
        end
    end
    return A
end

# Apply the recorded row interchanges `ipiv[k1:k2]` (global row indices) to the
# columns `c1:c2` of `A`.
function _laswp_cols!(
    ::Type{T},
    base::Ptr{T},
    lda::Int,
    ipivp::Ptr{Int},
    cstart::Int,
    cend::Int,
    k1::Int,
    k2::Int,
) where {T}
    c = cstart
    @inbounds while c + 4 <= cend
        col0 = _padd(base, (c + 0) * lda)
        col1 = _padd(base, (c + 1) * lda)
        col2 = _padd(base, (c + 2) * lda)
        col3 = _padd(base, (c + 3) * lda)
        for i in k1:k2
            p = unsafe_load(ipivp, i)
            if p != i
                t0 = unsafe_load(col0, i)
                t1 = unsafe_load(col1, i)
                t2 = unsafe_load(col2, i)
                t3 = unsafe_load(col3, i)
                unsafe_store!(col0, unsafe_load(col0, p), i)
                unsafe_store!(col1, unsafe_load(col1, p), i)
                unsafe_store!(col2, unsafe_load(col2, p), i)
                unsafe_store!(col3, unsafe_load(col3, p), i)
                unsafe_store!(col0, t0, p)
                unsafe_store!(col1, t1, p)
                unsafe_store!(col2, t2, p)
                unsafe_store!(col3, t3, p)
            end
        end
        c += 4
    end
    @inbounds while c < cend
        col = _padd(base, c * lda)
        for i in k1:k2
            p = unsafe_load(ipivp, i)
            if p != i
                t = unsafe_load(col, i)
                unsafe_store!(col, unsafe_load(col, p), i)
                unsafe_store!(col, t, p)
            end
        end
        c += 1
    end
    return nothing
end

function _laswp_pool_entry!(tr::Int, nt::Int, args)
    T, p0, lda, ipivp, c1, c2, k1, k2 = args
    ncols = c2 - c1 + 1
    c0 = (c1 - 1) + (tr * ncols) ÷ nt
    c1w = (c1 - 1) + ((tr + 1) * ncols) ÷ nt
    _laswp_cols!(T, p0, lda, ipivp, c0, c1w, k1, k2)
    return nothing
end

function _laswp_glob!(
    A::AbstractMatrix{T}, ipiv::Vector{Int}, c1::Int, c2::Int, k1::Int, k2::Int
) where {T}
    if _jl_native_simd() &&
        (T === Float64 || T === Float32) &&
        A isa StridedMatrix{T} &&
        stride(A, 1) == 1
        m = stride(A, 2)
        GC.@preserve A ipiv begin
            p0 = pointer(A)
            ncols = c2 - c1 + 1
            nthreads = _julia_blas_threads()
            nt = 1
            if nthreads > 1 &&
                ncols > 0 &&
                k2 >= k1 &&
                Int64(ncols) * (k2 - k1 + 1) >= Int64(20_000) * nthreads
                nt = min(nthreads, ncols)
            end
            if nt > 1
                _jpool_run!(
                    _laswp_pool_entry!, (T, p0, m, pointer(ipiv), c1, c2, k1, k2), nt
                )
            else
                _laswp_cols!(T, p0, m, pointer(ipiv), c1 - 1, c2, k1, k2)
            end
        end
        return A
    end
    @inbounds for c in c1:c2
        for i in k1:k2
            p = ipiv[i]
            if p != i
                t = A[i, c]
                A[i, c] = A[p, c]
                A[p, c] = t
            end
        end
    end
    return A
end

# Recursive right-looking LU of the panel `A[r0:r0+m-1, c0:c0+n-1]` with partial
# pivoting (`m >= n`), the `dgetrf`-with-recursive-panel kernel. `ipiv[c]` is
# written with the (global) pivot row for each global column `c = c0..c0+n-1`.
function _rec_lu!(
    A::AbstractMatrix{T}, ipiv::Vector{Int}, r0::Int, c0::Int, m::Int, n::Int, cutoff::Int
) where {T}
    if n <= cutoff
        return _unblocked_lu_panel!(A, ipiv, r0, c0, m, n)
    end
    n1 = n >> 1
    _rec_lu!(A, ipiv, r0, c0, m, n1, cutoff)
    # apply the left-half pivots (columns c0..c0+n1-1) to the right-half columns
    _laswp_glob!(A, ipiv, c0 + n1, c0 + n - 1, c0, c0 + n1 - 1)
    # U top: A[r0:r0+n1-1, c0+n1:c0+n-1] = L_diag⁻¹ · (permuted block)  (trsm)
    ldiv!(
        unitlower(view(A, r0:(r0 + n1 - 1), c0:(c0 + n1 - 1))),
        view(A, r0:(r0 + n1 - 1), (c0 + n1):(c0 + n - 1)),
    )
    if m > n1
        # trailing update: A[r0+n1:r0+m-1, c0+n1:c0+n-1] -= L·U  (gemm)
        _smul!(
            view(A, (r0 + n1):(r0 + m - 1), (c0 + n1):(c0 + n - 1)),
            view(A, (r0 + n1):(r0 + m - 1), c0:(c0 + n1 - 1)),
            view(A, r0:(r0 + n1 - 1), (c0 + n1):(c0 + n - 1)),
            -one(T),
            one(T),
        )
    end
    # factor the right half (pivoting confined to rows below the left block)
    _rec_lu!(A, ipiv, r0 + n1, c0 + n1, m - n1, n - n1, cutoff)
    # apply the right-half pivots (columns c0+n1..c0+n-1) to the left-half
    # columns (c0..c0+n1-1), keeping the already-factored L block in the final
    # pivot order (LAPACK's dlaswp with INCX = -1).
    _laswp_glob!(A, ipiv, c0, c0 + n1 - 1, c0 + n1, c0 + n - 1)
    return A
end

function _blocked_lu!(A::AbstractMatrix{T}, ipiv::Vector{Int}, bs::Int) where {T}
    m, n = size(A)
    cutoff = min(8, max(1, bs >> 3))
    j = 1
    @inbounds while j <= min(m, n)
        jb = min(bs, min(m, n) - j + 1)
        # factor the panel A[j:m, j:j+jb-1] with the recursive kernel (partial
        # pivoting over rows j..m; ipiv gets the global pivot rows)
        _rec_lu!(A, ipiv, j, j, m - j + 1, jb, cutoff)
        # apply the row interchanges to the left columns (1:j-1)
        if j > 1
            _laswp_glob!(A, ipiv, 1, j - 1, j, j + jb - 1)
        end
        if j + jb <= n
            # apply the row interchanges to the trailing columns (j+jb:n)
            _laswp_glob!(A, ipiv, j + jb, n, j, j + jb - 1)
            # block row of U: A[j:j+jb-1, j+jb:n] = L_diag⁻¹ · A[j:j+jb-1, j+jb:n] (trsm)
            ldiv!(
                unitlower(view(A, j:(j + jb - 1), j:(j + jb - 1))),
                view(A, j:(j + jb - 1), (j + jb):n),
            )
            # trailing update: A[j+jb:m, j+jb:n] -= A[j+jb:m, j:j+jb-1] · A[j:j+jb-1, j+jb:n] (gemm)
            if j + jb <= m
                _smul!(
                    view(A, (j + jb):m, (j + jb):n),
                    view(A, (j + jb):m, j:(j + jb - 1)),
                    view(A, j:(j + jb - 1), (j + jb):n),
                    -one(T),
                    one(T),
                )
            end
        end
        j += jb
    end
    return A
end

# ---------------------------------------------------------------------------
# QR (geqrf): blocked Householder with the compact-WY representation
# ---------------------------------------------------------------------------

# Unblocked (Level-2 BLAS) Householder QR of a panel (`dgeqr2`), producing the
# elementary reflectors (below the diagonal) and R (on/above), with `tau`.
function _unblocked_qr!(A::AbstractMatrix{T}, tau::AbstractVector{T}) where {T}
    m, n = size(A)
    @inbounds for j in 1:min(m, n)
        σ, τ = householder!(view(A, :, j), j, m)
        tau[j] = τ
        if j < n
            v = view(A, j:m, j:j)
            w = τ .* adjoint(v) * view(A, j:m, (j + 1):n)
            _smul!(view(A, j:m, (j + 1):n), v, w, -one(T), one(T))
        end
        A[j, j] = σ
    end
    return A
end

# Compact-WY triangular factor T of the block reflector H = H_1…H_k = I - V T Vᴴ.
function _larft!(V::AbstractMatrix{T}, tau::AbstractVector) where {T}
    k = size(V, 2)
    Tmat = fill!(Matrix{T}(undef, k, k), zero(T))
    Tmat[1, 1] = tau[1]
    for i in 2:k
        z = Vector{T}(undef, i - 1)
        _smul!(z, adjoint(view(V, :, 1:(i - 1))), view(V, :, i))  # z = V_prevᴴ v_i
        lmul!(upper(view(Tmat, 1:(i - 1), 1:(i - 1))), z)  # z = T·z
        z .*= -tau[i]
        copyto!(view(Tmat, 1:(i - 1), i), z)
        Tmat[i, i] = tau[i]
    end
    return Tmat
end

# Apply the block reflector Hᴴ = I - V Tᴴ Vᴴ to C from the left (Level-3 BLAS).
function _larfb!(
    V::AbstractMatrix{T}, Tmat::AbstractMatrix{T}, C::AbstractMatrix{T}
) where {T}
    k = size(V, 2)
    n = size(C, 2)
    W = Matrix{T}(undef, k, n)
    _smul!(W, adjoint(V), C)          # W = Vᴴ C (gemm)
    _smul!(W, adjoint(Tmat), copy(W)) # W = Tᴴ W (gemm; T is upper, k ≤ nb)
    _smul!(C, V, W, -one(T), one(T))  # C -= V W (gemm)
    return C
end

function _blocked_qr!(A::AbstractMatrix{T}, tau::Vector{T}, bs::Int) where {T}
    m, n = size(A)
    k = min(m, n)
    i = 1
    @inbounds while i <= k
        ib = min(bs, k - i + 1)
        # factor the panel A[i:m, i:i+ib-1] (elementary reflectors within the panel)
        _unblocked_qr!(view(A, i:m, i:(i + ib - 1)), view(tau, i:(i + ib - 1)))
        if i + ib <= n
            # The panel stores R on/above its diagonal (R's diagonal σ plus the
            # upper-triangular R entries) and the Householder vectors' subdiagonal
            # below it. The block reflector H = I - V T Vᴴ needs the unit-diagonal,
            # unit-lower-trapezoidal V: diagonal = 1, subdiagonal = the reflectors,
            # and a *zero* strictly-upper triangle (which would otherwise hold R).
            Vunit = zeros(T, m - i + 1, ib)
            @inbounds for j in 1:ib
                Vunit[j, j] = one(T)
                for r in (j + 1):(m - i + 1)
                    Vunit[r, j] = A[i + r - 1, i + j - 1]
                end
            end
            Tmat = _larft!(Vunit, view(tau, i:(i + ib - 1)))
            _larfb!(Vunit, Tmat, view(A, i:m, (i + ib):n))
        end
        i += ib
    end
    return A
end
