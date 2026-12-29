# Jabr: matrix algebra in Julia and Zig.
#
# This first slice provides the dependency-free infrastructure plus the dense
# level-3 (BLAS-3) kernel layer in two independent native implementations:
#   * `Jabr.JuliaBlas3`: pure-Julia packed/blocked kernels.
#   * `native/src/jabr.zig`: pure-Zig comptime-generic kernels.
#
# All kernels operate on row-major flat buffers with explicit leading
# dimensions (in elements). The native Zig benchmark binary is compared against
# the Julia implementation and OpenBLAS by `benchmark/bench_blas3.jl`.

module Jabr

include("blas3_julia.jl")
include("api.jl")

end # module Jabr
