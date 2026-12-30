# Simplicial (column-by-column) left-looking LDLᵀ factorization.
#
# Shared with `simplicial_cholesky` via the `LdltStyle` trait — see
# `cholesky/simplicial.jl` for the full implementation.

"""
    simplicial_ldlt(Ap, sym, p) -> LdltSimplicialFactor

Factor the already-permuted symmetric matrix `Ap` (symbolic structure `sym`) as
`Ap ≈ L * D * L'`, with `L` unit lower-triangular and `D` diagonal.
"""
function simplicial_ldlt(Ap::SparseMatrixCSC, sym::SymbolicFactor, p::Vector{Int})
    return _simplicial_factorize(LdltStyle(), Ap, sym, p, nothing, 0.0)
end
