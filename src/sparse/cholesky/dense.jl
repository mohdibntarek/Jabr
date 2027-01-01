# Dense Cholesky backend: for matrices whose factor is ~fully dense, fall back to
# the native blocked dense Cholesky (potrf-equivalent). L is kept as a dense-backed
# `SparseMatrixCSC` (the packed lower triangle, dense flag on) so the existing
# SimplicialFactor type is reused unchanged and the solve dispatches to dense BLAS
# triangular solves. `check` mirrors `cholesky!`.
function dense_cholesky(
    Ap::SparseMatrixCSC, p::Vector{Int}, check::Bool=true, blas::Symbol=:auto
) # COV_EXCL_LINE
    n = size(Ap, 1) # COV_EXCL_LINE
    M = Matrix(Ap) # COV_EXCL_LINE
    _with_blas(
        () -> _blocked_chol_lower!(M, _NB_CHOL, check),
        _blas_single_work(blas, Float64(n)^3 / 6.0, 8_000_000.0),
    ) # COV_EXCL_LINE
    nzval = Vector{eltype(Ap)}(undef, n * (n + 1) ÷ 2) # COV_EXCL_LINE
    k = 0 # COV_EXCL_LINE
    @inbounds for j in 1:n # COV_EXCL_LINE
        cnt = n - j + 1 # COV_EXCL_LINE
        copyto!(nzval, k + 1, M, (j - 1) * n + j, cnt) # COV_EXCL_LINE
        k += cnt # COV_EXCL_LINE
    end # COV_EXCL_LINE
    L = SparseMatrixCSC{eltype(Ap)}(:lower, n, n, nzval) # COV_EXCL_LINE
    colcount = [n - j + 1 for j in 1:n] # COV_EXCL_LINE
    return SimplicialFactor(L, p, invperm(p), colcount) # COV_EXCL_LINE
end
