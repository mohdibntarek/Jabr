# Dense LU backend: for matrices dense enough that a sparse multifrontal /
# supernodal factorization cannot amortize its assembly/scatter overhead against
# BLAS-3, fall back to the dense LU kernel. `L` and `U` are returned as
# dense-backed `SparseMatrixCSC` with packed triangular storage (`:lower` and
# `:upper`) so the existing LuFactor type is reused unchanged and the solve
# dispatches to dense BLAS triangular solves. `tol` is accepted for signature
# compatibility but ignored: partial pivoting is always used (the dense
# analogue of `pivot = :full`).
#
# Dispatch rule: `BlasFloat` inputs (Float32/Float64/ComplexF32/ComplexF64) use
# host LAPACK `getrf!`; all other scalar types (Dual, nested Dual, BigFloat,
# Double64, custom) use the native recursive blocked Julia LU (`_blocked_lu!`),
# preserving the element type with no conversion to Float32/Float64.

# Factor an owned column-major dense matrix `M` in place and pack the packed
# triangular L/U factors. `q` is the column permutation whose factor is stored.
# The caller supplies any row/column scaling (stored separately on LuFactor).
function _dense_lu_factor!(M::Matrix{T}, q::Vector{Int}, blas::Symbol) where {T}
    n = size(M, 1)
    size(M, 2) == n || throw(DimensionMismatch("LU requires a square matrix"))
    ipiv = Vector{Int}(undef, n)
    _with_blas(() -> _blocked_lu!(M, ipiv, _jul_nb_lu(T, n)),
               _dense_blas_single(blas))
    p = collect(1:n)
    @inbounds for k in 1:n
        j = ipiv[k]
        p[k], p[j] = p[j], p[k]
    end
    ntri = n * (n + 1) ÷ 2
    Lnz = Vector{T}(undef, ntri)
    Unz = Vector{T}(undef, ntri)
    _dense_pack_lu!(Lnz, Unz, M, n)
    L = SparseMatrixCSC{T}(:lower, n, n, Lnz)
    U = SparseMatrixCSC{T}(:upper, n, n, Unz)
    iq = invperm(q)
    return LuFactor(L, U, p, invperm(p), q, iq)
end

# Column-parallel dense scaling/permutation helpers for `_dense_lu_fast`.
# Keeping these as typed helpers avoids boxed captures in `_parfor_chunks`
# closures (the original loop reassigns `M` across branches) while preserving
# the exact per-column operation order of the serial loops.
function _dense_scale_cols!(M::Matrix{T}, R::Vector{T}, Cs::Vector{T}, n::Int) where {T}
    enabled = Threads.nthreads() > 1
    _parfor_chunks(n, enabled; min_elems=64) do _, lo, hi
        @inbounds for j in lo:hi
            cj = Cs[j]
            col = (j - 1) * n
            for i in 1:n
                M[col + i] = M[col + i] * R[i] * cj
            end
        end
    end
    return M
end

function _dense_permute_scale_cols!(Mq::Matrix{T}, M::Matrix{T},
                                    R::Vector{T}, Cs::Vector{T},
                                    q::Vector{Int}, n::Int) where {T}
    enabled = Threads.nthreads() > 1
    _parfor_chunks(n, enabled; min_elems=64) do _, lo, hi
        @inbounds for k in lo:hi
            c = q[k]
            cj = Cs[c]
            src = (c - 1) * n
            dst = (k - 1) * n
            for i in 1:n
                Mq[dst + i] = M[src + i] * R[i] * cj
            end
        end
    end
    return Mq
end

function _dense_permute_cols!(Mq::Matrix{T}, M::Matrix{T},
                              q::Vector{Int}, n::Int) where {T}
    enabled = Threads.nthreads() > 1
    _parfor_chunks(n, enabled; min_elems=64) do _, lo, hi
        @inbounds for k in lo:hi
            c = q[k]
            src = (c - 1) * n
            dst = (k - 1) * n
            for i in 1:n
                Mq[dst + i] = M[src + i]
            end
        end
    end
    return Mq
end

# Dense fast path used by `lu_factorize` for `method = :dense`: materialize A
# once, apply shift/scaling and the column permutation in dense loops (same
# operation order as `_shift_diag` + `_lu_scale` + `_scale_permute_columns`),
# then factor directly without constructing sparse CSC intermediates.
function _dense_lu_fast(
    A::AbstractMatrix, q::Vector{Int}, scale::Bool, shift::Real, blas::Symbol
)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("LU requires a square matrix"))
    M = A isa Matrix ? copy(A) :
        (A isa SparseMatrixCSC ? Matrix(A) : Matrix{eltype(A)}(A))
    T = eltype(M)
    if shift != 0
        @inbounds for i in 1:n
            M[i, i] = M[i, i] + shift
        end
    end
    TR = real(T)
    if scale
        R = fill!(Vector{T}(undef, n), one(T))
        Cs = fill!(Vector{T}(undef, n), one(T))
        rowsum = fill!(Vector{TR}(undef, n), zero(TR))
        # Single traversal computes column sums and row sums together (same
        # accumulation order as `_lu_scale`).
        @inbounds for j in 1:n
            s = zero(TR)
            for i in 1:n
                a = abs(M[i, j])
                s += a
                rowsum[i] += a
            end
            iszero(s) || (Cs[j] = inv(s))
        end
        @inbounds for i in 1:n
            iszero(rowsum[i]) || (R[i] = inv(rowsum[i]))
        end
        ident = true
        @inbounds for k in 1:n
            if q[k] != k
                ident = false
                break
            end
        end
        if ident
            _dense_scale_cols!(M, R, Cs, n)
        else
            Mq = Matrix{T}(undef, n, n)
            _dense_permute_scale_cols!(Mq, M, R, Cs, q, n)
            M = Mq
        end
    else
        R = fill!(Vector{T}(undef, n), one(T))
        Cs = fill!(Vector{T}(undef, n), one(T))
        ident = true
        @inbounds for k in 1:n
            if q[k] != k
                ident = false
                break
            end
        end
        if !ident
            Mq = Matrix{T}(undef, n, n)
            _dense_permute_cols!(Mq, M, q, n)
            M = Mq
        end
    end
    F = _dense_lu_factor!(M, q, blas)
    return LuFactor(F.L, F.U, F.p, F.ip, F.q, F.iq, R, Cs)
end

function dense_lu(A::SparseMatrixCSC, tol::Real = 0.0,
                  q::Vector{Int} = collect(1:size(A, 2)), blas::Symbol = :auto)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("LU requires a square matrix"))
    M = Matrix(A)                       # dense n×n
    return _dense_lu_factor!(M, q, blas)
end
