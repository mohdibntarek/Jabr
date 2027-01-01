# Right-looking supernodal LDLᵀ factorization (MTL5-inspired).
#
# Shared with `mtl5_cholesky` via the `LdltStyle` trait — see
# `cholesky/mtl5.jl` for the full implementation. The LDLᵀ variant factors each
# diagonal block with `ldl_lower!` (unit L + diagonal D) and scatters the Schur
# complement Loff · diag(D) · Loffᴴ to the ancestor supernodes.

function mtl5_ldlt(
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    blas::Symbol=:auto;
    enabled::Bool=false,
)
    return _mtl5_factorize(LdltStyle(), Ap, sym, p, nothing, blas; enabled=enabled)
end
