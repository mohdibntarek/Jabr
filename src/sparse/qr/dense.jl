# Dense QR backend: for matrices dense enough that a sparse Householder QR
# cannot amortize its scatter/gather against BLAS-3, run the dense Householder
# QR on the materialized matrix. `V` (the Householder vectors, with the unit
# diagonal stored explicitly) is a dense-backed `:lower` triangle and `R` is a
# dense-backed `:upper` triangle, so the existing `QrFactor` type and solve
# machinery are reused unchanged and the solve dispatches to dense BLAS-2
# kernels.
#
# Dispatch rule: `BlasFloat` inputs (Float32/Float64/ComplexF32/ComplexF64) use
# host LAPACK `geqrf!` (with caller-owned workspace); all other scalar types
# (Dual, nested Dual, BigFloat, Double64, custom) use the native compact-WY
# blocked Julia Householder QR (`_blocked_qr!`), preserving the element type
# with no conversion to Float32/Float64. Complex LAPACK reflectors carry a
# complex `tau` in LAPACK's convention `H = I - tau v vᴴ`; the Q operator
# conjugates `tau` when applying `Qᴴ`, and zero-tail reflectors are converted to
# the shared `householder!` convention (`tau = 2` with the pivot row negated).

# Factor an owned column-major dense matrix `A` in place, pack the Householder
# vectors / R and return a `QrFactor` for the permuted matrix `A[:, q]`.
function _dense_qr_factor!(
    A::Matrix{T}, q::Vector{Int}; rtol::Real=0.0, full::Bool=false, blas::Symbol=:auto
) where {T}
    m, n = size(A)
    m >= n || throw(DimensionMismatch("dense_qr requires m >= n"))
    tau = Vector{T}(undef, n)
    backend = _effective_dense_backend(T)
    _with_blas(
        () -> begin
            if backend === :lapack && _use_host_blas(T)
                if n > 0
                    work = Vector{T}(undef, max(1, 32 * n))
                    _qr_lapack_geqrf!(A, tau, work)
                    # LAPACK returns tau = 0 for a zero-subdiagonal column; the
                    # shared `householder!` convention flips the pivot row with
                    # tau = 2 so all backends (and the AD pullbacks) agree.
                    @inbounds for col in 1:n
                        if iszero(tau[col]) && !iszero(A[col, col])
                            tau[col] = T(2)
                            for cc in col:n
                                A[col, cc] = -A[col, cc]
                            end
                        end
                    end
                end
            else
                _blocked_qr!(A, tau, _jul_nb_qr(T, m, n))
            end
            nothing
        end,
        _dense_blas_single(blas),
    )

    Vnz = Vector{T}(undef, n * (2m - n + 1) ÷ 2)
    Rnz = Vector{T}(undef, n * (n + 1) ÷ 2)
    kV = 0
    kR = 0
    @inbounds for k in 1:n
        col = (k - 1) * m
        # v_k in V (packed `:lower`): [1; v_k] with the unit diagonal first
        Vnz[kV + 1] = one(T)
        kV += 1
        cnt = m - k
        if cnt > 0
            copyto!(Vnz, kV + 1, A, col + k + 1, cnt)
            kV += cnt
        end
        # R column k: rows 1..k (contiguous in A)
        copyto!(Rnz, kR + 1, A, col + 1, k)
        kR += k
    end

    V = SparseMatrixCSC{T}(:lower, m, n, Vnz)
    R = SparseMatrixCSC{T}(:upper, full ? m : n, n, Rnz)
    return QrFactor(
        V, R, tau, q, invperm(q), collect(1:m), m, n, Float64(rtol), full, false
    )
end

function dense_qr(
    C::SparseMatrixCSC{T},
    q::Vector{Int};
    rtol::Real=0.0,
    full::Bool=false,
    blas::Symbol=:auto,
) where {T}
    m, n = size(C)
    A = Matrix(C)                        # dense m×n working copy
    return _dense_qr_factor!(A, q; rtol=rtol, full=full, blas=blas)
end

# Materialize `A[:, q]` as an owned column-major `Matrix{T}` in one dense copy.
function _dense_permuted_copy(A::AbstractMatrix{T}, q::Vector{Int}) where {T}
    m, n = size(A)
    ident = true
    @inbounds for k in 1:n
        if q[k] != k
            ident = false
            break
        end
    end
    if ident
        return A isa Matrix ? copy(A) : Matrix(A)
    end
    M = Matrix{T}(undef, m, n)
    if A isa Matrix
        @inbounds for k in 1:n
            copyto!(M, (k - 1) * m + 1, A, (q[k] - 1) * m + 1, m)
        end
    else
        @inbounds for k in 1:n
            c = q[k]
            for i in 1:m
                M[i, k] = A[i, c]
            end
        end
    end
    return M
end

# Build `B = (A[:, q])ᵀ` (adjoint) as an owned column-major `n×m` Matrix.
function _dense_qr_transpose_copy(A::AbstractMatrix{T}, q::Vector{Int}) where {T}
    m, n = size(A)
    if A isa SparseMatrixCSC
        M = A.dense && A.triangular === :full ? reshape(copy(A.nzval), m, n) : Matrix(A)
        return _dense_qr_transpose_copy(M, q)
    end
    B = Matrix{T}(undef, n, m)
    # Cache-blocked adjoint transpose: contiguous reads along A's columns and
    # cache-resident writes into B (a naive row-major read pattern misses on
    # every element for large dense operands).
    BS = 32
    @inbounds for jb in 1:BS:n
        je = min(jb + BS - 1, n)
        for ib in 1:BS:m
            ie = min(ib + BS - 1, m)
            for j in jb:je
                c = q[j]
                for i in ib:ie
                    B[j, i] = conj(A[i, c])
                end
            end
        end
    end
    return B
end

# Return `true` when the dense-ish operand has at least half of its entries
# stored/nonzero; for such patterns `colamd`'s natural-fill early-out returns
# the identity permutation, so QR can skip the sparse pattern construction.
function _dense_qr_fill_half(A::AbstractMatrix, m::Int, n::Int)
    total = m * n
    total == 0 && return true
    thresh = total ÷ 2
    if A isa SparseMatrixCSC
        if A.dense
            A.triangular === :full || return false
            cnt = 0
            @inbounds for v in A.nzval
                if !iszero(v)
                    cnt += 1
                    cnt >= thresh && return true
                end
            end
            return cnt >= thresh
        end
        return length(A.nzval) >= thresh
    end
    cnt = 0
    @inbounds for v in A
        if !iszero(v)
            cnt += 1
            cnt >= thresh && return true
        end
    end
    return cnt >= thresh
end
