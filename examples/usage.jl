# Jabr usage example (Julia). From the repository root:
#   julia --project=. -t4 examples/usage.jl
using Jabr
using LinearAlgebra

A = [1.0 2.0 3.0; 4.0 5.0 6.0]       # 2A-3
B = [1.0 0.0; 0.0 1.0; 1.0 1.0]      # 3A-2
C = zeros(2, 2)

# GEMM sugar: C = alpha * A * B + beta * C. Ordinary column-major Julia
# matrices are mapped onto the row-major kernels with no copies. The default
# workspace is cached per task and element type.
gemm!(C, A, B, 1.0, 0.0; threads=4)
@assert C == A * B
println("A * B = ", C)

# Transposed and adjoint wrappers are zero-copy operands too.
gemm!(C, A, transpose(A))            # C = A * A^T
@assert C == A * transpose(A)

# SYRK updates only the requested triangle (the strict upper triangle stays
# untouched, here NaN).
S = fill(NaN, 2, 2)
syrk!(S, A; uplo=:L)
@assert S[1, 1] == 14 && S[2, 1] == 32 && S[2, 2] == 77 && isnan(S[1, 2])

# TRSM solves L * X = alpha * B in place (B is overwritten with X).
L = [2.0 0.0 0.0; 1.0 1.0 0.0; 0.0 3.0 4.0]
X = copy(B)
trsm!(L, X; side=:L, uplo=:L)
@assert L * X ≈ B

# RowMajorMatrix/ColMajorMatrix wrap flat buffers without copying; use
# `unbox` to get a Julia matrix sharing the same storage back.
rowdata = vec(permutedims(A))
rm = rowmajor(rowdata, size(A)...)
@assert pointer(rm) == pointer(rowdata) && Matrix(rm) == A
cm = colmajor(A)
@assert pointer(unbox(cm)) == pointer(A)

# Generic scalar types work through the same sugar API (here exact rationals).
R = Rational{Int}.(A)
R2 = Rational{Int}.(B)
Cq = zeros(Rational{Int}, 2, 2)
gemm!(Cq, R, R2, 1 // 3, 0 // 1)
@assert Cq == (1 // 3) .* (R * R2)
println("A * B / 3 = ", Cq)

# The low-level row-major API remains available under Jabr.JuliaBlas3.
rowmajor_flat(M::Matrix) = vec(permutedims(M))
matrix(v, rows, cols) = permutedims(reshape(v, cols, rows))
a, b = rowmajor_flat(A), rowmajor_flat(B)
c = zeros(2 * 2)
ws = Jabr.JuliaBlas3.Workspace(Float64, 4)
Jabr.JuliaBlas3.gemm_nn!(ws, c, 2, a, 3, b, 2, 2, 2, 3, 1.0, 0.0; threads=4)
@assert matrix(c, 2, 2) == A * B

println("All Julia examples passed.")
