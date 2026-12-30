# Port of the BLAS-level parts of LinearAlgebra's test/symmetric.jl (Julia
# 1.12, MIT license): "linalg binary ops" (mat*vec, mat*mat, rectangular
# products, products with triangular matrices, `mul!`) and "Multiplications
# symmetric/hermitian for T and S" (mixed element types, transposed/adjointed
# and nested wrappers). Symmetric/Hermitian operands are given as
#   * LinearAlgebra wrappers (`Symmetric`, `Hermitian`) around Jabr matrices
#     of each family and layout,
#   * Jabr's own views (`symmetric`, `hermitian`),
#   * packed matrices (`PackedSymmetric`, `PackedHermitian` of both families
#     and packing orders).
# Factorization-based parts (solvers, eigen, inv, det, ...) and non-BLAS
# functionality (`+`, `kron`, ...) are not part of this port.

module TestJabrSymmetric

using Test, LinearAlgebra, Jabr

const ZIG =
    Jabr.Zig.isavailable(Float32) &&
    Jabr.Zig.isavailable(Float64) &&
    Jabr.Zig.isavailable(ComplexF32) &&
    Jabr.Zig.isavailable(ComplexF64)
const DENSE = if ZIG
    (
        Jabr.Julia.ColMajorMatrix,
        Jabr.Julia.RowMajorMatrix,
        Jabr.Zig.ColMajorMatrix,
        Jabr.Zig.RowMajorMatrix,
    )
else
    (Jabr.Julia.ColMajorMatrix, Jabr.Julia.RowMajorMatrix)
end
const FAMS = ZIG ? (Jabr.Julia, Jabr.Zig) : (Jabr.Julia,)

# (name, herm::Bool -> (M, uplo) -> operand)
function symmakers()
    out = Any[]
    for (k, J) in enumerate(DENSE)
        push!(
            out,
            (
                "LA wrapper of $(nameof(J))",
                (h, M, u) -> (h ? Hermitian : Symmetric)(J(M), u),
            ),
        )
        push!(
            out,
            (
                "Jabr view of $(nameof(J))",
                (h, M, u) -> (h ? Jabr.hermitian : Jabr.symmetric)(J(M), u),
            ),
        )
    end
    for fam in FAMS, L in (ColMajor, RowMajor)
        push!(
            out,
            (
                "$fam.Packed{$L}",
                (h, M, u) ->
                    (h ? fam.PackedHermitian : fam.PackedSymmetric)(M; uplo=u, layout=L),
            ),
        )
    end
    return out
end

@testset "symmetric port: $eltya" for eltya in (Float32, Float64, ComplexF32, ComplexF64)
    n = 10
    areal = randn(n, n) / 2
    aimg = randn(n, n) / 2
    a = convert(Matrix{eltya}, eltya <: Complex ? complex.(areal, aimg) : areal)
    asym = transpose(a) + a
    aherm = a' + a
    x = convert(Vector{eltya}, randn(n))
    y = convert(Vector{eltya}, randn(n))
    b = convert(Matrix{eltya}, randn(n, n) / 2)
    rt = real(eltya) == Float32 ? 1e-4 : 1e-10
    for (mname, mk) in symmakers(),
        uplo in (:U, :L),
        J in DENSE[1:(length(DENSE) == 4 ? 3 : 2):end]

        S = mk(false, asym, uplo)
        H = mk(true, aherm, uplo)
        aJ = J(a)
        bothLA = S isa Union{Symmetric,Hermitian}  # `S * S` is LinearAlgebra's own method then
        @testset "$mname uplo=$uplo × $(nameof(J))" begin
            @testset "mat * vec" begin
                @test isapprox(S * x + y, asym * x + y; rtol=rt)
                xadj = transpose(x)
                @test isapprox(xadj * transpose(S), xadj * asym; rtol=rt)
                @test isapprox(x' * S, x' * asym; rtol=rt)
                @test isapprox(H * x + y, aherm * x + y; rtol=rt)
                @test isapprox(x' * H, x' * aherm; rtol=rt)
                @test isapprox(x' * H', x' * aherm; rtol=rt)
                yy = copy(y)
                @test isapprox(Jabr.mul!(yy, H, x, 2, 3), 2 * aherm * x + 3 * y; rtol=rt)
                yy = copy(y)
                @test isapprox(
                    Jabr.mul!(yy, transpose(S), x, 2, 3), 2 * asym * x + 3 * y; rtol=rt
                )
            end
            @testset "mat * mat" begin
                C = J(zeros(eltya, n, n))
                @test isapprox(H * aJ, aherm * a; rtol=rt)
                @test isapprox(aJ * H, a * aherm; rtol=rt)
                aa = J([a; a])
                a2 = J([a a])
                @test isapprox(aa * H, [a; a] * aherm; rtol=rt)
                @test isapprox(H * a2, aherm * [a a]; rtol=rt)
                bothLA || @test isapprox(H * H, aherm * aherm; rtol=rt)
                @test isapprox(Jabr.mul!(similar(aJ), H, H), aherm * aherm; rtol=rt)
                @test_throws DimensionMismatch H * Vector{eltya}(undef, n + 1)
                Jabr.mul!(C, aJ, H)
                @test isapprox(Matrix(C), a * aherm; rtol=rt)
                LinearAlgebra.mul!(C, aJ, H)
                @test isapprox(Matrix(C), a * aherm; rtol=rt)

                bothLA || @test isapprox(S * S, asym * asym; rtol=rt)
                @test isapprox(Jabr.mul!(similar(aJ), S, S), asym * asym; rtol=rt)
                @test isapprox(S * aJ, asym * a; rtol=rt)
                @test isapprox(aJ * S, a * asym; rtol=rt)
                @test isapprox(S * a2, asym * [a a]; rtol=rt)
                @test isapprox(aa * S, [a; a] * asym; rtol=rt)
                @test_throws DimensionMismatch S * Vector{eltya}(undef, n + 1)
                Jabr.mul!(C, aJ, S)
                @test isapprox(Matrix(C), a * asym; rtol=rt)

                for tri_b in (
                    UpperTriangular(J(triu(b))),
                    Jabr.upper(J(triu(b))),
                    FAMS[end].PackedTriangular(triu(b); uplo=:U),
                )
                    tb = Matrix(tri_b)
                    @test isapprox(
                        Matrix(transpose(H) * tri_b), transpose(aherm) * tb; rtol=rt
                    )
                    @test isapprox(
                        Matrix(tri_b * transpose(H)), tb * transpose(aherm); rtol=rt
                    )
                    @test isapprox(Matrix(H' * tri_b), aherm' * tb; rtol=rt)
                    @test isapprox(Matrix(tri_b * H'), tb * aherm'; rtol=rt)
                    @test isapprox(
                        Matrix(transpose(S) * tri_b), transpose(asym) * tb; rtol=rt
                    )
                    @test isapprox(
                        Matrix(tri_b * transpose(S)), tb * transpose(asym); rtol=rt
                    )
                    @test isapprox(Matrix(S' * tri_b), asym' * tb; rtol=rt)
                    @test isapprox(Matrix(tri_b * S'), tb * asym'; rtol=rt)
                end
            end
        end
    end
end

@testset "Multiplications symmetric/hermitian for $T and $S" for T in (Float32, Float64),
    S in (ComplexF32, ComplexF64),
    J in DENSE

    rt = 1e-4
    let A = transpose(Symmetric(J(rand(S, 3, 3)))),
        Bv = Vector(rand(T, 3)),
        Bm = J(rand(T, 3, 3))

        @test isapprox(A * Bv, Matrix(A) * Bv; rtol=rt)
        @test isapprox(A * Bm, Matrix(A) * Matrix(Bm); rtol=rt)
        @test isapprox(Bm * A, Matrix(Bm) * Matrix(A); rtol=rt)
    end
    let A = adjoint(Hermitian(J(rand(S, 3, 3)))),
        Bv = Vector(rand(T, 3)),
        Bm = J(rand(T, 3, 3))

        @test isapprox(A * Bv, Matrix(A) * Bv; rtol=rt)
        @test isapprox(A * Bm, Matrix(A) * Matrix(Bm); rtol=rt)
        @test isapprox(Bm * A, Matrix(Bm) * Matrix(A); rtol=rt)
    end
    for f in (transpose, adjoint)
        Ahrs = f(Hermitian(Symmetric(J(rand(T, 3, 3)))))
        Acs = f(Symmetric(J(rand(S, 3, 3))))
        Ahcs = f(Hermitian(Symmetric(J(rand(S, 3, 3)))))
        for X in (Ahrs, Acs, Ahcs), Y in (Ahrs, Acs, Ahcs)
            C = zeros(promote_type(eltype(X), eltype(Y)), 3, 3)
            @test isapprox(Jabr.mul!(C, X, Y), Matrix(X) * Matrix(Y); rtol=rt)
            @test isapprox(X * Matrix(Y), Matrix(X) * Matrix(Y); rtol=rt)
            @test isapprox(Matrix(X) * Y, Matrix(X) * Matrix(Y); rtol=rt)
        end
    end
end

end # module
