# `Jabr.BLAS` on Zig matrices and vectors: every level-1/2/3 routine with Zig
# arguments (the Zig kernels) against the same call on plain arrays (the
# Julia kernels, checked against LinearAlgebra in `linalg/blas.jl`). Zig
# arrays combine only with Zig arrays.

module TestZigBLAS

using Test, Random
using LinearAlgebra: LinearAlgebra
using Jabr
using Jabr: Zig
const JB = Jabr.BLAS

# Plain array -> Zig array (column- or row-major matrices); scalars and
# characters pass through.
tozig(x, ::Type{L}=ColMajor) where {L} = x
tozig(x::AbstractVector{<:Number}, ::Type{L}=ColMajor) where {L} = Zig.LayoutVector(copy(x))
function tozig(A::AbstractMatrix{<:Number}, ::Type{L}=ColMajor) where {L}
    return L === ColMajor ? Zig.ColMajorMatrix(copy(A)) : Zig.RowMajorMatrix(copy(A))
end
plain(x) = x
plain(x::Zig.LayoutVector) = Vector(x)
plain(x::Zig.LayoutMatrix) = Matrix(x)
plain(t::Tuple) = map(plain, t)
close(p, z; rtol) = isapprox(z, p; rtol=rtol)
close(p::Tuple, z::Tuple; rtol) = all(close(a, b; rtol=rtol) for (a, b) in zip(p, z))

# `f(args...)` on plain arrays and on Zig copies of the array arguments: the
# results (and every mutated argument) agree.
function same(f, args...; L=ColMajor, rtol=nothing)
    pargs = map(a -> a isa AbstractArray ? copy(a) : a, args)
    zargs = map(a -> tozig(a, L), args)
    rp = f(pargs...)
    rz = f(zargs...)
    T = eltype(first(filter(a -> a isa AbstractArray, args)))
    tol = rtol === nothing ? sqrt(eps(real(float(T)))) : rtol
    ok = close(rp, plain(rz); rtol=tol)
    for (p, z) in zip(pargs, zargs)
        p isa AbstractArray && (ok &= close(p, plain(z); rtol=tol))
    end
    return ok
end

const ZIG_TS = filter(Zig.isavailable, [Float32, Float64, ComplexF32, ComplexF64])

if isempty(ZIG_TS)
    @info "libjabr not available: skipping the Zig BLAS tests"
else
    Random.seed!(7)
    @testset "Jabr.BLAS on Zig arrays ($T, $L)" for T in ZIG_TS, L in (ColMajor, RowMajor)
        n = 5
        x, y = randn(T, n), randn(T, n)
        A, B, C = randn(T, n, n), randn(T, n, n), randn(T, n, n)
        D = A + 4n * one(A)  # well conditioned, for the solves
        a, b = T(2), T(3)
        @testset "level 1" begin
            @test same(JB.dot, x, y)
            @test same(JB.dotc, x, y)
            @test same(JB.dotu, x, y)
            @test same(JB.nrm2, x)
            @test same(JB.asum, x)
            @test same(JB.iamax, x)
            @test same((x, y) -> JB.axpy!(a, x, y), x, y)
            @test same((x, y) -> JB.axpby!(a, x, b, y), x, y)
            @test same(x -> JB.scal!(a, x), x)
            @test same((x, y) -> JB.blascopy!(3, x, 2, y, 1), x, y)
            @test same((x, y) -> JB.swap!(x, y), x, y)
            @test same((x, y) -> JB.rot!(x, y, real(T)(0.6), T(0.8)), x, y)
            # Strided forms and whole matrices (vec order) too.
            @test same((x, y) -> JB.dot(2, x, 2, y, 2), x, y)
            @test same(A -> JB.nrm2(A), A; L=L)
            @test same(A -> JB.iamax(A), A; L=L)
            @test same((A, B) -> JB.axpy!(a, A, B), A, B; L=L)
            # LinearAlgebra's level-1 functions run the same kernels.
            @test same(LinearAlgebra.dot, x, y)
            @test same(LinearAlgebra.norm, x)
            @test same(LinearAlgebra.norm, A; L=L)
            @test same(LinearAlgebra.dot, A, B; L=L)
            @test same((x, y) -> LinearAlgebra.axpy!(a, x, y), x, y)
            @test same((x, y) -> LinearAlgebra.axpby!(a, x, b, y), x, y)
        end
        @testset "level 2" begin
            @test same((A, x, y) -> JB.gemv!('N', a, A, x, b, y), A, x, y; L=L)
            @test same((A, x, y) -> JB.gemv!('T', a, A, x, b, y), A, x, y; L=L)
            @test same((A, x, y) -> JB.gemv!('C', a, A, x, b, y), A, x, y; L=L)
            @test same((A, x, y) -> JB.symv!('U', a, A, x, b, y), A, x, y; L=L)
            @test same((A, x) -> JB.trmv!('L', 'N', 'N', A, x), A, x; L=L)
            @test same((D, x) -> JB.trsv!('U', 'N', 'N', D, x), D, x; L=L)
            @test same((A, x, y) -> JB.ger!(a, x, y, A), A, x, y; L=L)
            @test same((A, x) -> JB.syr!('L', a, x, A), A, x; L=L)
            if T <: Complex
                @test same((A, x, y) -> JB.hemv!('L', a, A, x, b, y), A, x, y; L=L)
                @test same((A, x) -> JB.her!('U', real(a), x, A), A, x; L=L)
            end
        end
        @testset "level 3" begin
            @test same((A, B, C) -> JB.gemm!('N', 'N', a, A, B, b, C), A, B, C; L=L)
            @test same((A, B, C) -> JB.gemm!('T', 'C', a, A, B, b, C), A, B, C; L=L)
            @test same((A, B) -> JB.gemm('N', 'T', A, B), A, B; L=L)
            # α = 0: C is only scaled (the Zig scal kernel), A and B unread.
            @test same((A, B, C) -> Jabr.mul!(C, A, B, 0, b), A, B, C; L=L)
            @test same((A, x, y) -> Jabr.mul!(y, A, x, 0, b), A, x, y; L=L)
            @test same((A, B, C) -> JB.symm!('L', 'U', a, A, B, b, C), A, B, C; L=L)
            @test same((A, C) -> JB.syrk!('L', 'N', a, A, b, C), A, C; L=L)
            @test same((A, B, C) -> JB.syr2k!('U', 'T', a, A, B, b, C), A, B, C; L=L)
            @test same((A, B) -> JB.trmm!('L', 'U', 'N', 'N', a, A, B), A, B; L=L)
            @test same((D, B) -> JB.trsm!('R', 'L', 'T', 'N', a, D, B), D, B; L=L)
            if T <: Complex
                @test same((A, B, C) -> JB.hemm!('R', 'L', a, A, B, b, C), A, B, C; L=L)
                @test same((A, C) -> JB.herk!('U', 'C', real(a), A, real(b), C), A, C; L=L)
            end
        end
        @testset "Zig arrays combine only with Zig arrays" begin
            zA, zx = tozig(A, L), tozig(x)
            @test_throws ArgumentError JB.dot(zx, y)
            @test_throws ArgumentError JB.gemv!('N', a, zA, x, b, copy(y))
            @test_throws ArgumentError JB.gemm!('N', 'N', a, zA, B, b, copy(C))
            @test_throws ArgumentError JB.gemm!('N', 'N', a, A, B, b, tozig(C, L))
            @test_throws ArgumentError zA * x
            @test_throws ArgumentError zA * B
            @test_throws ArgumentError Jabr.mul!(copy(C), zA, tozig(B, L))
            # Mixed element types among Zig arrays: no silent Julia fallback.
            S = T <: Complex ? real(T) : complex(T)
            if Zig.isavailable(S)
                @test_throws ArgumentError JB.dot(zx, tozig(randn(S, n)))
            end
            # Results stay on Zig.
            @test zA * zx isa Zig.LayoutVector{T}
            @test zA * zA isa Zig.LayoutMatrix{T}
            @test JB.gemm('N', 'N', zA, zA) isa Zig.LayoutMatrix{T}
            @test JB.gemv('N', zA, zx) isa Zig.LayoutVector{T}
            @test JB.syrk('U', 'N', zA) isa Zig.LayoutMatrix{T}
            @test view(zA, :, 2) isa Zig.LayoutVector{T}
        end
    end
end

end # module TestZigBLAS
