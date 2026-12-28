# AlJabr: matrix algebra in Julia — dense and sparse matrix factorizations and
# direct solvers. This first slice contains the sparse CSC core, AMD ordering,
# symbolic analysis, simplicial Cholesky/LDLᵀ, solves and refactorization.

module AlJabr

using LinearAlgebra

# Shared threading seam (`_resolve_parallel`, `_run_threaded_region`).
include("threading.jl")

# Threaded/serial parallel-for primitive shared by sparse kernels/orderings.
include("parallel.jl")

# Minimal self-contained compressed-sparse-column matrix type.
include("sparse.jl")

# Direct sparse factorization core (flattened directly into AlJabr).
include("direct.jl")

end # module AlJabr
