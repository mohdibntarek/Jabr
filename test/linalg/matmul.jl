# Port of the BLAS-level parts of LinearAlgebra's test/matmul.jl (Julia 1.12,
# MIT license): every check runs with the operands converted to each Jabr
# matrix type (both families, both layouts) and through `*`, `Jabr.mul!` and
# `LinearAlgebra.mul!`. Sections about LinearAlgebra internals (`gemm_wrapper`,
# `matmul2x2!`, generic element types such as matrices of matrices,
# allocation counts of its BLAS wrappers) have no Jabr counterpart and are
# omitted.

module TestJabrMatmul

using Test, LinearAlgebra, Jabr

const ZIG =
    Jabr.Zig.isavailable(Float32) &&
    Jabr.Zig.isavailable(Float64) &&
    Jabr.Zig.isavailable(ComplexF32) &&
    Jabr.Zig.isavailable(ComplexF64)
const CONVERTERS = if ZIG
    (
        Jabr.Julia.ColMajorMatrix,
        Jabr.Julia.RowMajorMatrix,
        Jabr.Zig.ColMajorMatrix,
        Jabr.Zig.RowMajorMatrix,
    )
else
    (Jabr.Julia.ColMajorMatrix, Jabr.Julia.RowMajorMatrix)
end

# Both mul! entry points (LinearAlgebra's forwards to Jabr for Jabr operands).
const MULS = (Jabr.mul!, LinearAlgebra.mul!)

@testset "matmul port: $J" for J in CONVERTERS
    # Zig matrices combine only with Zig arrays of their element type: plain
    # views and vectors are converted explicitly (`zmat`, `zvec`), and the mixed
    # cases are checked to throw.
    isz = J <: Jabr.Zig.LayoutMatrix
    zmat(X) = isz ? J(copy(X)) : X
    zvec(x) = isz ? ZigVector(copy(x)) : x
    @testset "matrices with zero dimensions" begin
        for (dimsA, dimsB, dimsC) in (
            ((0, 5), (5, 3), (0, 3)),
            ((3, 5), (5, 0), (3, 0)),
            ((3, 0), (0, 4), (3, 4)),
            ((0, 5), (5, 0), (0, 0)),
            ((0, 0), (0, 4), (0, 4)),
            ((3, 0), (0, 0), (3, 0)),
            ((0, 0), (0, 0), (0, 0)),
        )
            @test J(Matrix{Float64}(undef, dimsA)) * J(Matrix{Float64}(undef, dimsB)) ==
                zeros(dimsC)
            C = J(fill(NaN, dimsC))
            @test Jabr.mul!(C, J(zeros(dimsA)), J(zeros(dimsB))) == zeros(dimsC)
        end
        @test J(Matrix{Float64}(undef, 5, 0)) |> t -> t't == zeros(0, 0)
        @test J(Matrix{Float64}(undef, 5, 0)) |> t -> t * t' == zeros(5, 5)
        @test J(Matrix{ComplexF64}(undef, 5, 0)) |> t -> t't == zeros(0, 0)
        @test J(Matrix{ComplexF64}(undef, 5, 0)) |> t -> t * t' == zeros(5, 5)
    end

    @testset "2x2 matmul" begin
        AA = Float64[1 2; 3 4]
        BB = Float64[5 6; 7 8]
        AAi = AA + (0.5 * im) .* BB
        BBi = BB + (2.5 * im) .* AA[[2, 1], [2, 1]]
        for A in (J(AA), zmat(view(AA, 1:2, 1:2))), B in (J(BB),)
            @test A * B == [19 22; 43 50]
            @test *(transpose(A), B) == [26 30; 38 44]
            @test *(A, transpose(B)) == [17 23; 39 53]
            @test *(transpose(A), transpose(B)) == [23 31; 34 46]
        end
        for Ai in (J(AAi), zmat(view(AAi, 1:2, 1:2))), Bi in (J(BBi),)
            @test Ai * Bi == [-21 + 53.5im -4.25 + 51.5im; -12 + 95.5im 13.75 + 85.5im]
            @test *(adjoint(Ai), Bi) == [68.5 - 12im 57.5 - 28im; 88 - 3im 76.5 - 25im]
            @test *(Ai, adjoint(Bi)) ==
                [64.5 + 5.5im 43 + 31.5im; 104 - 18.5im 80.5 + 31.5im]
            @test *(adjoint(Ai), adjoint(Bi)) ==
                [-28.25 - 66im 9.75 - 58im; -26 - 89im 21 - 73im]
            @test_throws DimensionMismatch J([1.0 2; 0 0; 0 0]) * J([1.0 2])
        end
        for mul in MULS
            @test_throws DimensionMismatch mul(
                J(Matrix{Float64}(undef, 3, 3)), J(AA), J(BB)
            )
        end
    end

    @testset "3x3 matmul" begin
        AA = Float64[1 2 3; 4 5 6; 7 8 9] .- 5
        BB = Float64[1 0 5; 6 -10 3; 2 -4 -1]
        AAi = AA + (0.5 * im) .* BB
        BBi = BB + (2.5 * im) .* AA[[2, 1, 3], [2, 3, 1]]
        A, B = J(AA), J(BB)
        @test A * B == [-26 38 -27; 1 -4 -6; 28 -46 15]
        @test *(adjoint(A), B) == [-6 2 -25; 3 -12 -18; 12 -26 -11]
        @test *(A, adjoint(B)) == [-14 0 6; 4 -3 -3; 22 -6 -12]
        @test *(adjoint(A), adjoint(B)) == [6 -8 -6; 12 -9 -9; 18 -10 -12]
        Ai, Bi = J(AAi), J(BBi)
        @test Ai * Bi == [
            -44.75 + 13im 11.75 - 25im -38.25 + 30im;
            -47.75 - 16.5im -51.5 + 51.5im -56 + 6im;
            16.75 - 4.5im -53.5 + 52im -15.5im
        ]
        @test *(adjoint(Ai), Bi) == [
            -21 + 2im -1.75 + 49im -51.25 + 19.5im;
            25.5 + 56.5im -7 - 35.5im 22 + 35.5im;
            -3 + 12im -32.25 + 43im -34.75 - 2.5im
        ]
        @test *(Ai, adjoint(Bi)) == [
            -20.25 + 15.5im -28.75 - 54.5im 22.25 + 68.5im;
            -12.25 + 13im -15.5 + 75im -23 + 27im;
            18.25 + im 1.5 + 94.5im -27 - 54.5im
        ]
        @test *(adjoint(Ai), adjoint(Bi)) == [
            1 + 2im 20.75 + 9im -44.75 + 42im;
            19.5 + 17.5im -54 - 36.5im 51 - 14.5im;
            13 + 7.5im 11.25 + 31.5im -43.25 - 14.5im
        ]
        @test_throws DimensionMismatch J([1.0 2 3; 0 0 0; 0 0 0]) * J([1.0 2 3])
        for mul in MULS
            @test_throws DimensionMismatch mul(J(Matrix{Float64}(undef, 4, 4)), A, B)
        end
    end

    @testset "matrix algebra with subarrays (stride != 1) and Jabr matrices" begin
        A = reshape(map(Float64, 1:20), 5, 4)
        Aref = A[1:2:end, 1:2:end]
        Asub = view(A, 1:2:5, 1:2:4)
        b = [1.2, -2.5]
        @test J(Aref) * zvec(b) == Asub * b
        if isz
            @test_throws ArgumentError J(Aref) * b
            @test_throws ArgumentError transpose(Asub) * J(Aref)
            @test_throws ArgumentError J(Aref) * transpose(Asub)
            Asub = J(copy(Asub))
        end
        @test *(transpose(Asub), J(Aref)) == *(transpose(Aref), Aref)
        @test *(J(Aref), transpose(Asub)) == *(Aref, transpose(Aref))
        Ai = A .+ im
        Aref = Ai[1:2:end, 1:2:end]
        Asub = zmat(view(Ai, 1:2:5, 1:2:4))
        @test *(adjoint(Asub), J(Aref)) == *(adjoint(Aref), Aref)
        @test *(J(Aref), adjoint(Asub)) == *(Aref, adjoint(Aref))
    end

    @testset "matrix x matrix with negative stride" begin
        M = reshape(map(Float64, 1:77), 7, 11)
        N = reshape(map(Float64, 1:63), 9, 7)
        U = view(M, 7:-1:1, 11:-2:1)
        V = view(N, 7:-1:2, 7:-1:1)
        if isz
            @test_throws ArgumentError U * J(Matrix(V))
            @test_throws ArgumentError Jabr.mul!(J(zeros(7, 7)), U, V)
        else
            @test U * J(Matrix(V)) ≈ Matrix(U) * Matrix(V)
            @test J(Matrix(U)) * V ≈ Matrix(U) * Matrix(V)
            C = J(zeros(7, 7))
            @test Matrix(Jabr.mul!(C, U, V)) ≈ Matrix(U) * Matrix(V)
        end
    end

    @testset "Complex matrix x real matrix/vector (issue #29224)" for T in
                                                                      (Float32, Float64)
        if isz
            # Zig arrays do not mix element types.
            A = J(randn(complex(T), 4, 4))
            @test_throws ArgumentError A * J(randn(T, 4, 4))
            @test_throws ArgumentError A * ZigVector(randn(T, 4))
            @test_throws ArgumentError Jabr.mul!(
                J(zeros(complex(T), 4, 4)), A, J(randn(T, 4, 4))
            )
            continue
        end
        A0 = randn(complex(T), 10, 10)
        B0 = randn(T, 10, 10)
        for Bax1 in (1:5, 2:2:10),
            Bax2 in (1:5, 2:2:10), Aax1 in (1:5, 2:2:10),
            Aax2 in (1:5, 2:2:10)

            A = J(copy(view(A0, Aax1, Aax2)))
            B = view(B0, Bax1, Bax2)
            @test A * B ≈ Matrix(A) * B
            @test A * J(copy(B)) ≈ Matrix(A) * B
            @test A * transpose(J(copy(B))) ≈ Matrix(A) * transpose(B)
            C = J(zeros(complex(T), size(A, 1), size(B, 2)))
            @test Matrix(Jabr.mul!(C, A, J(copy(B)))) ≈ Matrix(A) * B
        end
        x = randn(T, 10)
        for Aax1 in (1:5, 2:2:10), Aax2 in (1:5, 2:2:10), indx in (1:5, 1:2:10, 6:-1:2)
            A = J(copy(view(A0, Aax1, Aax2)))
            vx = view(x, indx)
            @test A * vx ≈ Matrix(A) * x[indx]
            y = zeros(complex(T), size(A, 1))
            @test Jabr.mul!(y, A, vx) ≈ Matrix(A) * x[indx]
        end
    end

    @testset "real matrix x complex vec" for T in (Float32, Float64), n in (4, 5)
        M = J(reshape(Vector{T}(1:(n ^ 2)), n, n))
        v = convert(Vector{Complex{T}}, (1:n) .+ im .* (4 .+ (1:n)))
        ref(Mx, vx) = [mapreduce(*, +, row, vx) for row in eachrow(Matrix(Mx))]
        if isz
            @test_throws ArgumentError M * v
            @test_throws ArgumentError M * ZigVector(v)
            continue
        end
        @test M * v ≈ ref(M, v)
        for op in (transpose, adjoint)
            @test op(M) * v ≈ ref(op(M), v)
        end
    end

    @testset "issue #15286: strided destination" begin
        A = J(reshape(map(Float64, 1:20), 5, 4))
        # Zig: a padded Zig submatrix as the destination.
        C = isz ? J(zeros(8, 8)) : zeros(8, 8)
        sC = isz ? view(C, 2:5, 3:6) : view(C, 1:2:8, 1:2:8)
        isz && @test_throws ArgumentError Jabr.mul!(
            view(zeros(8, 8), 1:2:8, 1:2:8), transpose(A), A
        )
        B = J(reshape(map(Float64, -9:10), 5, 4))
        for mul in MULS
            @test mul(sC, transpose(A), A) == Matrix(A)' * Matrix(A)
            @test mul(sC, transpose(A), B) == Matrix(A)' * Matrix(B)
        end
        Aim = J(reshape(map(Float64, 1:20), 5, 4) .- im)
        C = isz ? J(zeros(ComplexF64, 8, 8)) : zeros(ComplexF64, 8, 8)
        sC = isz ? view(C, 2:5, 3:6) : view(C, 1:2:8, 1:2:8)
        B = J(reshape(map(Float64, -9:10), 5, 4) .+ im)
        for mul in MULS
            @test mul(sC, adjoint(Aim), Aim) == Matrix(Aim)' * Matrix(Aim)
            @test mul(sC, adjoint(Aim), B) == Matrix(Aim)' * Matrix(B)
        end
    end

    @testset "syrk & herk (products of a matrix with its transpose)" begin
        AA = reshape(1:1503, 501, 3) .- 750.0
        res = Float64[
            135228751 9979252 -115270247;
            9979252 10481254 10983256;
            -115270247 10983256 137236759
        ]
        A = J(collect(AA))
        @test *(transpose(A), A) == res
        @test *(adjoint(A), transpose(J(collect(AA')))) == res
        @test Jabr.syrk(A, 1.0; trans=:T, uplo=:U) |> triu == triu(res)
        Ai = J(AA .- im)
        @test *(adjoint(Ai), Ai) == (AA .- im)' * (AA .- im)
        @test Jabr.herk(Ai, 1.0; trans=:C, uplo=:L) |> tril ==
            tril((AA .- im)' * (AA .- im))
    end

    @testset "#13593, #13488: aliased output" begin
        a = J(rand(3, 3))
        b = J(rand(3, 3))
        for mul in MULS
            @test_throws ArgumentError mul(a, a, b)
            @test_throws ArgumentError mul(a, b, a)
            @test_throws ArgumentError mul(a, a, a)
            @test_throws ArgumentError mul(a, transpose(a), b)
        end
    end

    @testset "strong zero" begin
        for α in Any[false, 0.0, 0], n in 1:4, mul in MULS
            T = Float64
            C = J(ones(T, n, n))
            A = J(fill(T(NaN), n, n))
            B = J(ones(T, n, n))
            @test Matrix(mul(copy(C), A, B, α, 1.0)) == Matrix(C)
            x = zvec(ones(T, n))
            @test mul(zvec(ones(T, n)), A, x, α, 1.0) == ones(T, n)
        end
        for α in Any[false, 0.0, 0], β in Any[false, 0.0, 0], n in 1:4, mul in MULS
            T = Float64
            C = J(fill(T(NaN), n, n))
            A = J(fill(T(NaN), n, n))
            B = J(fill(T(NaN), n, n))
            @test iszero(Matrix(mul(copy(C), A, B, α, β)))
        end
        # β = 0 never reads C, also when α ≠ 0.
        C = J(fill(NaN, 3, 3))
        @test Matrix(Jabr.mul!(C, J(ones(3, 3)), J(ones(3, 3)), 1.0, 0.0)) ==
            fill(3.0, 3, 3)
    end

    @testset "mul!() with non-const alpha, beta" begin
        f!(C, A, B, alphas, betas) = Jabr.mul!(C, A, B, alphas[1], betas[1])
        for d in (2, 3, 4)
            A = J(rand(d, d))
            B = copy(A)
            C = copy(A)
            R = 1.0 * Matrix(A) * Matrix(B) + 0.5 * Matrix(C)
            @test Matrix(f!(C, A, B, [1.0], [0.5])) ≈ R
        end
    end

    @testset "vector-matrix multiplication" begin
        a = zvec([1.0, 2])
        A = J(reshape([1.0, 2], 2, 1))
        B = J([1.0 2])
        @test a * B ≈ Matrix(A) * Matrix(B)
        B = J(reshape([1.0, 2], 2, 1))
        @test a * B' ≈ Matrix(A) * Matrix(B)'
        @test a * transpose(B) ≈ Matrix(A) * transpose(Matrix(B))
    end

    @testset "issue #1147: error messages" begin
        T = Float64
        for f in (J, Jabr.symmetric ∘ J)
            @test_throws "incompatible dimensions for matrix multiplication" f(
                zeros(T, 0, 0)
            ) * J(
                zeros(T, 1, 5)
            )
            @test_throws "incompatible dimensions for matrix multiplication" f(
                zeros(T, 0, 0)
            ) * zeros(T, 1)
            @test_throws "incompatible dimensions for matrix multiplication" Jabr.mul!(
                zeros(T, 0, 0), f(zeros(T, 1, 1)), zeros(T, 0, 0)
            )
            @test_throws "incompatible destination size" Jabr.mul!(
                zeros(T, 0, 2), f(zeros(T, 1, 1)), zeros(T, 1, 2)
            )
            @test_throws "incompatible destination size" Jabr.mul!(
                zeros(T, 1, 0), f(zeros(T, 1, 1)), zeros(T, 1, 2)
            )
            @test_throws "incompatible destination size" Jabr.mul!(
                zeros(T, 0, 0), f(zeros(T, 1, 1)), zeros(T, 1)
            )
            @test_throws "incompatible destination size" Jabr.mul!(
                zeros(T, 0), f(zeros(T, 1, 1)), zeros(T, 1)
            )
        end
    end
end

end # module
