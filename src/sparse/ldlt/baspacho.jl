# Multifrontal LDLᵀ factorization (Duff & Reid-style; BaSpaCho-inspired).
#
# Shared with `baspacho_cholesky` via the `LdltStyle` trait — see
# `cholesky/baspacho.jl` for the full implementation. The LDLᵀ variant factors
# each diagonal block with `ldl_lower!` (unit L + diagonal D) and passes the
# Schur complement F_EE - Loff·diag(D)·Loffᴴ up the assembly tree.

function baspacho_ldlt(
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    enabled::Bool,
    blas::Symbol=:auto,
)
    return _baspacho_factorize(LdltStyle(), Ap, sym, p, enabled, nothing, blas)
end
