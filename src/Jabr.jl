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

# Precompile workload: the real direct/packed GEMM kernels (unrolled register
# tiles per transpose flag, alpha mode and ISA) take 10-40 s to compile, so a
# first GEMM would otherwise stall for that long. Every branch of the GEMM core
# is compiled statically, so one small serial product per real type caches all
# of them in the package image (native code is shared by every entry point).
# The `precompile_workload = false` preference skips it (faster precompiles
# while developing, slow first GEMM).
const _PREF_PRECOMPILE_WORKLOAD = let
    v = @load_preference("precompile_workload", true)
    v isa Bool || push!(
        _PREF_ERRORS,
        "Jabr preference `precompile_workload` must be a Bool; got $(repr(v)) (treated as true)",
    )
    v !== false
end
if _PREF_PRECOMPILE_WORKLOAD && ccall(:jl_generating_output, Cint, ()) == 1
    let
        for T in (Float64, Float32)
            A = ones(T, 8, 4)
            B = ones(T, 4, 8)
            C = zeros(T, 8, 8)
            gemm!(C, A, B, one(T), zero(T); threads=1)
        end
    end
end

end # module Jabr
