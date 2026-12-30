# Dense kernels used by the sparse factorization backends.
#
# Dispatch rule (see `blas.jl`): `BlasFloat` (`Float32`/`Float64`/`ComplexF32`/
# `ComplexF64`) uses host BLAS/LAPACK; every other scalar type (Dual, nested
# Dual, BigFloat, DoubleFloats, custom scalars) uses the type-generic Julia
# kernels. No element data is ever converted to `Float32`/`Float64` to select a
# path. `_BLAS_MIN` is only a dispatch-overhead threshold for tiny blocks.

# Below this block width the pure-Julia scalar kernels beat the BLAS/LAPACK
# dispatch overhead (Symmetric/UpperTriangular wrapper construction, LAPACK
# entry, workspace checks). Supernodes of width 1-2 dominate grid/FEM matrices,
# so this threshold is hit on nearly every supernode there.
const _BLAS_MIN = 4

# ---------------------------------------------------------------------------
# Dense Cholesky of a diagonal block (in place, lower triangle -> L)
# ---------------------------------------------------------------------------

"""
    chol_lower!(A; check = true)

Compute the dense Cholesky factorization `A = L L'` in place, using only the
lower triangle of `A`. On return the lower triangle of `A` holds `L`.

`check` controls positive-definiteness validation (mirroring `cholesky!`):
when `true`, a non-positive pivot throws `PosDefException(j)`. When `false`, the
*pure-Julia* kernel replaces the pivot by `sqrt(abs(·))` so the factorization
completes without throwing (the factor is then meaningless for the offending
columns); the BLAS/LAPACK path simply skips the positivity check (producing
`NaN`/`Inf` for non-positive pivots).
"""
function chol_lower!(A::AbstractMatrix{T}; check::Bool=true) where {T}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("matrix must be square"))
    if _zig_blas_active(T) && _zcm(A)
        return Zig._dense_blas_chol_lower!(A, check)
    elseif _use_host_blas(T) && n > _BLAS_MIN && _effective_blas_backend(T) === :host
        return _lapack_chol_lower!(A, check)
    elseif n > _BLAS_MIN
        return _generic_chol_lower!(A, check)
    else
        return _generic_chol_lower!(A, check)
    end
end

function _generic_chol_lower!(A::AbstractMatrix{T}, check::Bool) where {T}
    n = size(A, 1)
    @inbounds for j in 1:n
        d = real(A[j, j])
        @simd for k in 1:(j - 1)
            d -= abs2(A[j, k])
        end
        if d > 0
            d = sqrt(d)
        elseif check
            throw(PosDefException(j))
        else
            d = sqrt(abs(d))
        end
        A[j, j] = d
        dinv = inv(d)
        for i in (j + 1):n
            s = A[i, j]
            @simd for k in 1:(j - 1)
                s -= A[i, k] * conj(A[j, k])
            end
            A[i, j] = s * dinv
        end
    end
    return A
end

# ---------------------------------------------------------------------------
# Off-diagonal block solve:  Loff <- Loff / Ld'  (Ld lower triangular)
# ---------------------------------------------------------------------------

function offdiag_solve!(Loff::AbstractMatrix{T}, Ld::AbstractMatrix) where {T}
    if _zig_blas_active(T) &&
        eltype(Ld) === T &&
        _zcm(Loff) &&
        _zcm(Ld) &&
        size(Ld, 1) == size(Loff, 2) &&
        size(Ld, 2) == size(Loff, 2)
        return Zig._dense_blas_trsm_right_lower_trans!(Loff, Ld, false)
    elseif _use_host_blas_active(T) && eltype(Ld) === T && size(Ld, 1) > _BLAS_MIN
        rdiv!(Loff, UpperTriangular(adjoint(Ld)))
    elseif size(Ld, 1) > _BLAS_MIN &&
        Loff isa StridedMatrix &&
        Ld isa StridedMatrix &&
        stride(Loff, 1) == 1 &&
        stride(Ld, 1) == 1
        _rdiv_upper_adj!(Loff, Ld)
    else
        _generic_rdiv_upper_adjoint!(Loff, Ld)
    end
    return Loff
end

function _generic_rdiv_upper_adjoint!(X::AbstractMatrix, Ld::AbstractMatrix)
    m, w = size(X)
    @inbounds for i in 1:m
        for j in 1:w
            s = conj(X[i, j])
            @simd for k in 1:(j - 1)
                s -= Ld[j, k] * conj(X[i, k])
            end
            X[i, j] = conj(s / Ld[j, j])
        end
    end
    return X
end

# ---------------------------------------------------------------------------
# Symmetric rank-k update: C <- α * A * A' + β * C  (lower triangle only)
# ---------------------------------------------------------------------------

function symm_rankk_update!(C::AbstractMatrix, A::AbstractMatrix, α, β)
    T = eltype(C)
    n = size(C, 1)
    k = size(A, 2)
    if _zig_blas_active(T) && eltype(A) === T && _zcm(C) && _zcm(A) && size(A, 1) == n
        return Zig._dense_blas_syrk_lower!(A, C, α, β)
    elseif n > _BLAS_MIN && (T === Float32 || T === Float64)
        return _syrk!(C, A, α, β)
    elseif _use_host_blas_active(T) && n > _BLAS_MIN
        if T <: Real
            # A * A' restricted to the lower triangle (BLAS-3 syrk)
            _syrk!(C, A, α, β)
        else
            # A * Aᴴ restricted to the lower triangle (BLAS-3 herk). herk! only
            # accepts real α/β, so reject a complex scale explicitly (the generic
            # fallback supports complex α/β).
            (isreal(α) && isreal(β)) || throw(
                ArgumentError(
                    "symm_rankk_update!: α and β must be real for the Hermitian BLAS path",
                ),
            )
            _herk!(C, A, real(α), real(β))
        end
    elseif T <: Real
        _generic_syrk!(C, A, α, β)
    else
        _generic_herk!(C, A, α, β)
    end
    return C
end

# ---------------------------------------------------------------------------
# LDLᵀ dense kernels (no pivoting; D is a diagonal of 1×1 blocks)
#
# A = L D Lᴴ with L unit lower-triangular and D diagonal (real). There is no
# LAPACK kernel for unpivoted LDLᵀ, so the diagonal-block factorization is a
# pure-Julia loop; the triangular solves still use BLAS where possible.
# ---------------------------------------------------------------------------

"""
    ldl_lower!(A)

Compute `A = L D Lᴴ` in place (L unit lower-triangular, D diagonal). On return
the strict lower triangle of `A` holds `L` and the diagonal holds `D`.
"""
function ldl_lower!(A::AbstractMatrix{T}) where {T}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("matrix must be square"))
    if n > _BLAS_MIN && T !== Bool
        return _blocked_ldl_lower!(A, 32)
    end
    @inbounds for j in 1:n
        d = real(A[j, j])
        @simd for k in 1:(j - 1)
            d -= abs2(A[j, k]) * real(A[k, k])
        end
        A[j, j] = d
        iszero(d) && throw(SingularException(j))
        dinv = inv(d)
        for i in (j + 1):n
            s = A[i, j]
            @simd for k in 1:(j - 1)
                s -= A[i, k] * real(A[k, k]) * conj(A[j, k])
            end
            A[i, j] = s * dinv
        end
    end
    return A
end

# Blocked (right-looking) LDLᵀ with BLAS-3 kernels, mirroring LAPACK's blocked
# `dsytrf` but *without* pivoting (the supernodal LDLᵀ backends are unpivoted).
# Each panel's diagonal block is factored by the scalar left-looking kernel, then
# the off-diagonal block is solved with `trsm` and the Schur complement applied
# with `gemm`. Only the lower triangle is read/written; `D` stays on the diagonal.
function _blocked_ldl_lower!(A::AbstractMatrix{T}, bs::Int) where {T}
    n = size(A, 1)
    TR = real(T)
    j = 1
    @inbounds while j <= n
        jb = min(bs, n - j + 1)
        j2 = j + jb - 1

        # factor the diagonal panel block A[j:j2, j:j2]. This is right-looking:
        # prior panels' Schur complements have already updated A[j:j2, j:j2], so
        # the within-panel factorization only subtracts columns j..jj-1.
        for jj in j:j2
            d = real(A[jj, jj])
            @simd for k in j:(jj - 1)
                d -= abs2(A[jj, k]) * real(A[k, k])
            end
            A[jj, jj] = d
            iszero(d) && throw(SingularException(jj))
            dinv = inv(d)
            for i in (jj + 1):j2
                s = A[i, jj]
                @simd for k in j:(jj - 1)
                    s -= A[i, k] * real(A[k, k]) * conj(A[jj, k])
                end
                A[i, jj] = s * dinv
            end
        end

        if j2 < n
            Loff = view(A, (j2 + 1):n, j:j2)
            Lp = view(A, j:j2, j:j2)
            # Loff <- Loff / Lpᴴ (unit-lower triangular solve), then scale by 1/D
            if Loff isa StridedMatrix &&
                Lp isa StridedMatrix &&
                stride(Loff, 1) == 1 &&
                stride(Lp, 1) == 1
                _rdiv_upper_adj!(Loff, Lp; unit_diag=true)
            elseif _use_host_blas_active(T)
                rdiv!(Loff, adjoint(UnitLowerTriangular(Lp)))
            else
                _generic_rdiv_unit_upper_adjoint!(Loff, Lp)
            end
            for kk in j:j2
                dinv = inv(real(A[kk, kk]))
                for i in (j2 + 1):n
                    A[i, kk] *= dinv
                end
            end
            # Schur complement: A[j2+1:n, j2+1:n] -= Loff · D · Loffᴴ
            Dp = Vector{TR}(undef, jb)
            for kk in 1:jb
                Dp[kk] = real(A[j + kk - 1, j + kk - 1])
            end
            W = Matrix{T}(undef, n - j2, jb)
            @inbounds for kk in 1:jb, i in 1:(n - j2)
                W[i, kk] = Loff[i, kk] * Dp[kk]
            end
            C22 = view(A, (j2 + 1):n, (j2 + 1):n)
            if C22 isa StridedMatrix && Loff isa StridedMatrix
                _jul_gemm_nt!(-one(T), W, Loff, one(T), C22)
            else
                _smul!(C22, W, transpose(conj(Loff)), -one(T), one(T))
            end
        end
        j += jb
    end
    return A
end

# Off-diagonal block solve: Loff <- Loff / (D Ldᴴ)  == (Loff / Ldᴴ) scaled by D⁻¹.
function offdiag_solve_ldl!(Loff::AbstractMatrix{T}, Ld::AbstractMatrix) where {T}
    if _use_host_blas_active(T) && eltype(Ld) === T && size(Ld, 1) > _BLAS_MIN
        rdiv!(Loff, adjoint(UnitLowerTriangular(Ld)))
    elseif size(Ld, 1) > _BLAS_MIN &&
        Loff isa StridedMatrix &&
        Ld isa StridedMatrix &&
        stride(Loff, 1) == 1 &&
        stride(Ld, 1) == 1
        _rdiv_upper_adj!(Loff, Ld; unit_diag=true)
    else
        _generic_rdiv_unit_upper_adjoint!(Loff, Ld)
    end
    m, w = size(Loff)
    @inbounds for j in 1:w
        dinv = inv(Ld[j, j])
        for i in 1:m
            Loff[i, j] *= dinv
        end
    end
    return Loff
end

function _generic_rdiv_unit_upper_adjoint!(X::AbstractMatrix, Ld::AbstractMatrix)
    m, w = size(X)
    @inbounds for i in 1:m
        for j in 1:w
            s = conj(X[i, j])
            @simd for k in 1:(j - 1)
                s -= Ld[j, k] * conj(X[i, k])
            end
            X[i, j] = conj(s)
        end
    end
    return X
end

# Symmetric update C <- α * A * Diagonal(d) * Aᴴ + β * C (lower triangle only).
#
# For BlasFloat this is a weighted rank-k update expressed as a BLAS-3 gemm
# (`W = A·Diagonal(d)` then `C += α·W·Aᴴ`), which — unlike `syrk`/`herk` — works
# for an *indefinite* `d` (no √d needed). The full triangle is written, but the
# supernodal callers only read the lower one. `α`/`β` must be real for the BLAS
# path (the generic fallback supports complex scales).
function rankk_d_update!(C::AbstractMatrix, A::AbstractMatrix, d::AbstractVector, α, β)
    T = eltype(C)
    n = size(A, 1)
    if n > _BLAS_MIN && isreal(α) && isreal(β) && T !== Bool
        W = Matrix{T}(undef, n, length(d))
        @inbounds for k in 1:length(d), i in 1:n
            W[i, k] = A[i, k] * d[k]
        end
        if C isa StridedMatrix &&
            W isa StridedMatrix &&
            A isa StridedMatrix &&
            stride(C, 1) == 1 &&
            stride(A, 1) == 1
            if _use_host_blas_active(T) && eltype(A) === T
                _smul!(C, W, adjoint(A), α, β)
            else
                _jul_gemm_nt!(α, W, A, β, C)
            end
        else
            _smul!(C, W, adjoint(A), α, β)
        end
    else
        @inbounds for j in 1:n, i in j:n # COV_EXCL_LINE
            s = zero(T) # COV_EXCL_LINE
            @simd for k in 1:length(d) # COV_EXCL_LINE
                s += A[i, k] * d[k] * conj(A[j, k]) # COV_EXCL_LINE
            end
            C[i, j] = iszero(β) ? α * s : α * s + β * C[i, j] # COV_EXCL_LINE
        end # COV_EXCL_LINE
    end
    return C
end

# Parallel dense packing helpers for the dense fast paths (packing lower/upper
# triangles is a serial O(n²) phase that becomes a visible fraction of a
# multithreaded O(n³) factorization at T4/T8). Column ranges own disjoint output
# slices, so the parallel result is bitwise identical to the serial loop.
@inline function _dense_pack_lower!(nz::Vector{T}, M::AbstractMatrix{T}, n::Int) where {T}
    enabled = Threads.nthreads() > 1
    _parfor_chunks(n, enabled; min_elems=64) do _, lo, hi
        @inbounds for j in lo:hi
            lb = ((j - 1) * (2n - j + 2)) ÷ 2 + 1
            cnt = n - j + 1
            copyto!(nz, lb, M, (j - 1) * n + j, cnt)
        end
    end
    return nz
end

@inline function _dense_pack_lu!(
    Lnz::Vector{T}, Unz::Vector{T}, M::AbstractMatrix{T}, n::Int
) where {T}
    enabled = Threads.nthreads() > 1
    _parfor_chunks(n, enabled; min_elems=64) do _, lo, hi
        @inbounds for j in lo:hi
            col = (j - 1) * n
            lb = ((j - 1) * (2n - j + 2)) ÷ 2 + 1
            Lnz[lb] = one(T)
            cntL = n - j
            if cntL > 0
                copyto!(Lnz, lb + 1, M, col + j + 1, cntL)
            end
            ub = ((j - 1) * j) ÷ 2 + 1
            copyto!(Unz, ub, M, col + 1, j)
        end
    end
    return nothing
end
