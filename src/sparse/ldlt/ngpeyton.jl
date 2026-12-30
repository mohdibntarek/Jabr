# Left-looking supernodal LDLᵀ factorization (Ng & Peyton-style).
#
# Shared with `ngpeyton_cholesky` via the `LdltStyle` trait — see
# `cholesky/ngpeyton.jl` for the driver and the `_ngpeyton_ldlt_supernode!`
# gather loop. The LDLᵀ variant carries the diagonal D in the middle of the
# descendant update (US · diag(D_d) · USᴴ) and factors with `ldl_lower!`.

function ngpeyton_ldlt(
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    enabled::Bool,
    blas::Symbol=:auto,
)
    return _ngpeyton_factorize(LdltStyle(), Ap, sym, p, enabled, nothing, blas)
end
