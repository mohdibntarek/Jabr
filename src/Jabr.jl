# Jabr: matrix algebra in Julia and Zig.
#
# Layers, from high to low level:
#   * Matrix types: `AbstractLayoutMatrix{T,L}` with two families sharing one
#     storage format (a `Memory` plus offset, rows, cols, leading dimension),
#     `Jabr.Julia.{Row,Col}MajorMatrix` (pure-Julia kernels) and
#     `Jabr.Zig.{Row,Col}MajorMatrix` (native Zig kernels via `libjabr`).
#   * LinearAlgebra-style API (`Jabr.mul!`, `lmul!`, `rmul!`, `ldiv!`,
#     `rdiv!`, `*`, `\`, `/`) with Jabr's own views (`conjview`, `lower`,
#     `upper`, `symmetric`, `hermitian`, ...). No LinearAlgebra dependency;
#     an optional extension integrates its functions and wrappers.
#   * BLAS-named sugar (`gemm!`, `syrk!`, ... `trsm!`) on any matrices, and
#     `Jabr.BLAS`: all of BLAS 1/2/3 with `LinearAlgebra.BLAS` signatures.
#   * Kernels: `Jabr.JuliaBlas3` (flat row-major buffers + flag-level cores),
#     `Jabr.JuliaBlas12` (level 1/2, dense/band/packed storage)
#     and the Zig kernels in `native/src/jabr.zig`.

module Jabr

include("blas3_julia.jl")
include("blas12_julia.jl")
include("layout.jl")
include("packed.jl")
include("julia_matrix.jl")
include("zig_preferences.jl")
include("zig.jl")
include("views.jl")
include("api.jl")
include("linalg.jl")
include("blas.jl")
include("factorization_kernels.jl")
include("factorizations.jl")
include("spectral.jl")
include("spectral_dc.jl")
include("spectral_dc_values.jl")
include("spectral_real.jl")
include("spectral_tile.jl")
include("packed_ops.jl")
include("sparse/direct.jl")

function __init__()
    Zig._init!()
    return nothing
end

end # module Jabr
