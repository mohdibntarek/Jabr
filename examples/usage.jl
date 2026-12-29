# Jabr usage example (Julia). From the repository root:
#   julia --project=. -t4 examples/usage.jl
using Jabr.JuliaBlas3

# Matrices are row-major flat vectors with a leading dimension `ld`:
# element (i, j) (1-based) of a matrix lives at index (i - 1) * ld + j.
rowmajor(M::Matrix) = vec(permutedims(M))
matrix(v, rows, cols) = permutedims(reshape(v, cols, rows))

A = [1.0 2.0 3.0; 4.0 5.0 6.0]       # 2×3
B = [1.0 0.0; 0.0 1.0; 1.0 1.0]      # 3×2
a, b = rowmajor(A), rowmajor(B)
c = zeros(2 * 2)

# A workspace holds the packing buffers. Size it for the most threads any
# call will use; calls may use fewer.
ws = Workspace(Float64, 4)

# GEMM: C = alpha * A * B + beta * C.
gemm_nn!(ws, c, 2, a, 3, b, 2, 2, 2, 3, 1.0, 0.0; threads=4)
@assert matrix(c, 2, 2) == A * B
println("A * B = ", matrix(c, 2, 2))

# GEMM with B transposed: C = A * Aᵀ.
gemm_nt!(ws, c, 2, a, 3, a, 3, 2, 2, 3)
@assert matrix(c, 2, 2) == A * A'

# SYRK: lower triangle of C = A * Aᵀ (the strict upper triangle is untouched).
s = fill(NaN, 2 * 2)
syrk_lower!(ws, s, 2, a, 3, 2, 3)
@assert s[1] == 14 && s[3] == 32 && s[4] == 77 && isnan(s[2])

# TRSM: solve L * X = alpha * B in place (B is overwritten with X).
L = [2.0 0.0 0.0; 1.0 1.0 0.0; 0.0 3.0 4.0]
x = copy(b)
trsm_lower!(ws, rowmajor(L), 3, x, 2, 3, 2)
@assert L * matrix(x, 3, 2) ≈ B

# Any scalar type works through the generic path, here exact rationals.
wsq = Workspace(Rational{Int})
cq = zeros(Rational{Int}, 2 * 2)
gemm_nn!(wsq, cq, 2, Rational{Int}.(a), 3, Rational{Int}.(b), 2, 2, 2, 3, 1 // 3, 0 // 1)
@assert matrix(cq, 2, 2) == Rational{Int}.(A * B) .// 3
println("A * B / 3 = ", matrix(cq, 2, 2))

println("All Julia examples passed.")
