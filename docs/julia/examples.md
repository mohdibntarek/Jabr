# Full Julia example

The complete runnable Julia example from `examples/usage.jl` (run it with
`julia --project=. -t4 examples/usage.jl` from the repository root). The
Zig-backed sections run when `libjabr` is enabled via the `compile_zig` /
`zig_types` preferences for the element types they use.

```julia
# Jabr usage example (Julia). From the repository root:
#   julia --project=. -t4 examples/usage.jl
# The Zig-backed sections run when libjabr is enabled via `compile_zig = true`
# in Jabr's preferences and compiled for the element types used there. No
# No Julia LinearAlgebra needed: Jabr defines its own `mul!`, `ldiv!`, ... and the
# `Jabr.BLAS` module.
using Jabr

# ---------------------------------------------------------------------------
# Matrix types. Julia.* run the pure-Julia kernels, Zig.* the Zig kernels;
# both store their elements in a Julia `Memory`, so converting between the
# families (and to/from the matching layout of `Matrix`) is zero-copy.
# ---------------------------------------------------------------------------
A = ColMajorMatrix([1.0 2.0 3.0; 4.0 5.0 6.0])        # Jabr.Julia.ColMajorMatrix, 2×3
B = RowMajorMatrix([1.0 0.0; 0.0 1.0; 1.0 1.0])       # Jabr.Julia.RowMajorMatrix, 3×2

C = A * B                     # GEMM on the Julia kernels; mixed layouts are fine
@assert C == [4.0 5.0; 10.0 11.0]
println("A * B = ", Matrix(C))

# mul!(C, A, B, α, β): C = α A B + β C in place, with the usual Julia LinearAlgebra
# semantics (strong zero for β = 0, aliasing checks, DimensionMismatch).
Jabr.mul!(C, A, B, 2.0, 1.0)
@assert C == 3 .* [4.0 5.0; 10.0 11.0]

# transpose/adjoint/conjview are zero-copy operands.
G = A * transpose(A)
@assert G == [14.0 32.0; 32.0 77.0]

# Generic element types run on the Julia kernels (here exact rationals).
Q = ColMajorMatrix(Rational{Int}[1 2; 3 4])
@assert Q * Q == Rational{Int}[7 10; 15 22]

# ---------------------------------------------------------------------------
# Structured operands: views over dense matrices, and packed storage.
# ---------------------------------------------------------------------------
L = ColMajorMatrix([2.0 0.0 0.0; 1.0 1.0 0.0; 0.0 3.0 4.0])
X = lower(L) \ B              # triangular solve (TRSM); the upper part of L is never read
@assert Matrix(L * X) ≈ Matrix(B)
S = symmetric(ColMajorMatrix([2.0 1.0; 99.0 3.0]), :U)    # only the upper triangle is read
@assert Matrix(S * ColMajorMatrix([1.0 0.0; 0.0 1.0])) == [2.0 1.0; 1.0 3.0]

# Packed matrices store one triangle (n(n+1)/2 elements).
P = PackedSymmetric([4.0 1.0; 1.0 3.0]; uplo=:L)
@assert length(storage(P)) == packedlength(2) == 3
@assert P * [1.0, 1.0] == [5.0, 4.0]
rankupdate!(P, [1.0, 2.0], 1.0)                           # P += x xᵀ (SPR)
@assert Matrix(P) == [5.0 3.0; 3.0 7.0]
T = PackedTriangular([1.0 2.0; 0.0 3.0]; uplo=:U)
@assert T \ [3.0, 3.0] == [1.0, 1.0]

# ---------------------------------------------------------------------------
# Jabr.BLAS mirrors LinearAlgebra.BLAS (levels 1, 2 and 3) on Jabr's kernels.
# ---------------------------------------------------------------------------
x = [1.0, 2.0, 3.0];
y = [1.0, 1.0, 1.0]
@assert Jabr.BLAS.dot(x, y) == 6.0
Jabr.BLAS.axpy!(2.0, x, y)                                # y = 2x + y
@assert y == [3.0, 5.0, 7.0]
@assert Jabr.BLAS.nrm2([3.0, 4.0]) == 5.0
z = Jabr.BLAS.gemv('N', 1.0, Matrix(A), [1.0, 1.0, 1.0])
@assert z == [6.0, 15.0]

# The BLAS-3 sugar takes any operands, with keyword options.
Cs = fill(NaN, 2, 2)
syrk!(Cs, Matrix(A); uplo=:L)                             # only the lower triangle is written
@assert Cs[1, 1] == 14 && Cs[2, 1] == 32 && Cs[2, 2] == 77 && isnan(Cs[1, 2])

# Flat buffers and Julia matrices are wrapped without copies.
rowdata = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
rm = rowmajor(rowdata, 2, 3)
@assert rm[2, 1] == 4.0 && pointer(rm) == pointer(rowdata)
M = [1.0 2.0; 3.0 4.0]
@assert pointer(unbox(colmajor(M))) == pointer(M)

# ---------------------------------------------------------------------------
# Zig kernels: same API, Zig.* types (and every Zig float type, including
# Float80/Float128 and their complex counterparts, when compiled in).
# ---------------------------------------------------------------------------
if Jabr.Zig.isavailable(Float64)
    Az = ZigColMajorMatrix(A)                 # zero-copy: shares A's memory
    @assert storage(Az) === storage(A)
    Bz = ZigRowMajorMatrix(B)                 # Zig takes only Zig arrays
    @assert Az * Bz == A * B                  # runs on the Zig kernels
    xz = ZigVector(x)                         # zero-copy Zig vector
    @assert Jabr.BLAS.dot(xz, xz) == 14.0     # Jabr.BLAS on the Zig kernels
    if Jabr.Zig.isavailable(Float80)
        F = ZigRowMajorMatrix(Float80.([1.0 2.0; 3.0 4.0]))
        @assert Float64.(Matrix(F * F)) == [7.0 10.0; 15.0 22.0]
    end
    if Jabr.Zig.isavailable(ComplexF64)
        Pz = ZigPackedHermitian(ComplexF64[2 1 + im; 1 - im 3]; uplo=:U)
        @assert Pz * ZigVector(ComplexF64[1, 0]) == ComplexF64[2, 1 - im]
    end
    println("Zig examples passed.")
end

println("All Julia examples passed.")
```
