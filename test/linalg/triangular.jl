# Port of the BLAS-level parts of LinearAlgebra's test/testtriag.jl (Julia
# 1.12, MIT license): triangular × triangular and triangular × dense products
# and solves, with every transpose/adjoint combination, for triangular
# operands given as
#   * LinearAlgebra wrappers (`UpperTriangular`, `UnitLowerTriangular`, ...)
#     around Jabr matrices of each family and layout,
#   * Jabr's own views (`upper`, `unitlower`, ...),
#   * packed triangular matrices (`PackedTriangular`, `ZigPackedTriangular`,
#     both packing orders),
# and dense operands of each Jabr family/layout. LinearAlgebra's assertions
# about result *types* (e.g. `A1 * A2 isa UpperTriangular`), its
# `SingularException` check (Jabr follows BLAS and does not test the
# diagonal) and non-BLAS functionality (`kron`, `+`, `errorbounds`, ...) are
# not part of this port.

module TestJabrTriangular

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

const KINDS = (
    (UpperTriangular, :U, false),
    (UnitUpperTriangular, :U, true),
    (LowerTriangular, :L, false),
    (UnitLowerTriangular, :L, true),
)
jview(t) =
    if t === UpperTriangular
        Jabr.upper
    elseif t === UnitUpperTriangular
        Jabr.unitupper
    elseif t === LowerTriangular
        Jabr.lower
    else
        Jabr.unitlower
    end

famof(J) = J <: Jabr.Zig.LayoutMatrix ? Jabr.Zig : Jabr.Julia

# Triangular operand makers: (name, family, (t, uplo, unit, M) -> operand).
function makers(k::Int)
    J = DENSE[mod1(k, length(DENSE))]
    fam = FAMS[mod1(k, length(FAMS))]
    L = isodd(k) ? ColMajor : RowMajor
    return (
        ("LA wrapper of $(nameof(J))", famof(J), (t, u, un, M) -> t(J(M))),
        ("Jabr view of $(nameof(J))", famof(J), (t, u, un, M) -> jview(t)(J(M))),
        (
            "$fam.PackedTriangular{$L}",
            fam,
            (t, u, un, M) -> fam.PackedTriangular(M; uplo=u, unit=un, layout=L),
        ),
    )
end

# Dense operands combined with a triangular operand of family `fam`: Zig
# operands combine only with Zig arrays (converted explicitly here); the
# Julia family takes plain arrays.
tofam(fam, X::AbstractMatrix) = fam === Jabr.Zig ? Jabr.Zig.ColMajorMatrix(copy(X)) : X
tofam(fam, x::AbstractVector) = fam === Jabr.Zig ? ZigVector(copy(x)) : x

function trimat(::Type{T}, n, uplo) where {T}
    X = T <: Complex ? complex.(randn(n, n), randn(n, n)) : randn(n, n)
    U = cholesky(X'X).U
    return convert(Matrix{T}, uplo === :U ? U : copy(U'))
end

const PORT = "triangular"
# runtests.jl splits this port across CI jobs by element type; run directly,
# it covers every type.
_eltypes(Ts) = isdefined(Main, :jabr_eltypes) ? Main.jabr_eltypes(PORT, Ts) : Ts
_misc() = !isdefined(Main, :jabr_group) || Main.jabr_group(PORT * "-real")

@testset "triangular port: $elty1" for elty1 in _eltypes((Float64, ComplexF64, Float32))
    n = 9
    rt = elty1 == Float32 ? 1e-3 : 1e-8
    for (k, (t1, uplo1, unit1)) in enumerate(KINDS), (mname, fam, mk) in makers(k)
        M0 = trimat(elty1, n, uplo1)
        A1 = mk(t1, uplo1, unit1, M0)
        M1 = Matrix(t1(M0))
        @test Matrix(A1) == M1
        @testset "$mname $t1 × triangular" begin
            for (t2, uplo2, unit2) in KINDS
                M2s = trimat(elty1, n, uplo2)
                A2 = mk(t2, uplo2, unit2, M2s)
                M2 = Matrix(t2(M2s))
                @test isapprox(A1 * A2, M1 * M2; rtol=rt)
                @test isapprox(transpose(A1) * A2, transpose(M1) * M2; rtol=rt)
                @test isapprox(
                    transpose(A1) * adjoint(A2), transpose(M1) * adjoint(M2); rtol=rt
                )
                @test isapprox(
                    adjoint(A1) * transpose(A2), adjoint(M1) * transpose(M2); rtol=rt
                )
                @test isapprox(A1'A2, M1'M2; rtol=rt)
                @test isapprox(A1 * transpose(A2), M1 * transpose(M2); rtol=rt)
                @test isapprox(A1 * A2', M1 * M2'; rtol=rt)
                @test isapprox(
                    transpose(A1) * transpose(A2), transpose(M1) * transpose(M2); rtol=rt
                )
                @test isapprox(A1'A2', M1'M2'; rtol=rt)
                @test isapprox(A1 / A2, M1 / M2; rtol=rt)
                @test isapprox(A1 \ A2, M1 \ M2; rtol=rt)
                offsizeA = tofam(fam, Matrix{elty1}(I, n + 1, n + 1))
                @test_throws DimensionMismatch offsizeA / A2
                @test_throws DimensionMismatch offsizeA / transpose(A2)
                @test_throws DimensionMismatch offsizeA / A2'
                @test_throws DimensionMismatch offsizeA * A2
                @test_throws DimensionMismatch offsizeA * transpose(A2)
                @test_throws DimensionMismatch offsizeA * A2'
                @test_throws DimensionMismatch transpose(A2) * offsizeA
                @test_throws DimensionMismatch A2' * offsizeA
                @test_throws DimensionMismatch A2 * offsizeA
                # In-place with a dense right-hand side of each family.
                D = tofam(fam, Matrix(A2))
                @test isapprox(Jabr.lmul!(adjoint(A1), copy(D)), M1' * M2; rtol=rt)
                @test isapprox(
                    Jabr.lmul!(transpose(A1), copy(D)), transpose(M1) * M2; rtol=rt
                )
                @test isapprox(Jabr.ldiv!(adjoint(A1), copy(D)), M1' \ M2; rtol=rt)
                @test isapprox(
                    Jabr.ldiv!(transpose(A1), copy(D)), transpose(M1) \ M2; rtol=rt
                )
                @test isapprox(Jabr.rmul!(copy(D), adjoint(A1)), M2 * M1'; rtol=rt)
                @test isapprox(
                    Jabr.rmul!(copy(D), transpose(A1)), M2 * transpose(M1); rtol=rt
                )
                @test isapprox(Jabr.rdiv!(copy(D), adjoint(A1)), M2 / M1'; rtol=rt)
                @test isapprox(
                    Jabr.rdiv!(copy(D), transpose(A1)), M2 / transpose(M1); rtol=rt
                )
            end
        end
        @testset "$mname $t1 × dense" begin
            if fam === Jabr.Zig
                # Zig arrays combine only with Zig arrays of their element type.
                Jm = Jabr.Julia.ColMajorMatrix(M1)
                @test_throws ArgumentError A1 * Jm
                @test_throws ArgumentError A1 * M1[:, 1]
                elty1 === ComplexF64 ||
                    @test_throws ArgumentError A1 * Jabr.Zig.ColMajorMatrix(ComplexF64.(M1))
            end
            for eltyB in unique((elty1, ComplexF64)), J in DENSE
                famof(J) === fam && (fam === Jabr.Julia || eltyB === elty1) || continue
                Bm = convert(
                    Matrix{eltyB}, (elty1 <: Complex ? real(M1) : M1) * fill(1.0, n, n)
                )
                B = J(Bm)
                b = Bm[:, 1]
                bf = tofam(fam, b)
                @test isapprox(A1 * bf, M1 * b; rtol=rt)
                @test isapprox(A1 * B, M1 * Bm; rtol=rt)
                @test isapprox(transpose(A1) * bf, transpose(M1) * b; rtol=rt)
                @test isapprox(A1'bf, M1'b; rtol=rt)
                @test isapprox(transpose(A1) * B, transpose(M1) * Bm; rtol=rt)
                @test isapprox(A1'B, M1'Bm; rtol=rt)
                @test isapprox(A1 * transpose(B), M1 * transpose(Bm); rtol=rt)
                @test isapprox(adjoint(A1) * transpose(B), M1' * transpose(Bm); rtol=rt)
                @test isapprox(
                    transpose(A1) * adjoint(B), transpose(M1) * adjoint(Bm); rtol=rt
                )
                @test isapprox(A1 * B', M1 * Bm'; rtol=rt)
                @test isapprox(B * A1, Bm * M1; rtol=rt)
                @test isapprox(transpose(bf) * A1, transpose(b) * M1; rtol=rt)
                @test isapprox(bf'A1, b'M1; rtol=rt)
                @test isapprox(transpose(B) * A1, transpose(Bm) * M1; rtol=rt)
                @test isapprox(transpose(B) * adjoint(A1), transpose(Bm) * M1'; rtol=rt)
                @test isapprox(
                    adjoint(B) * transpose(A1), adjoint(Bm) * transpose(M1); rtol=rt
                )
                @test isapprox(B'A1, Bm'M1; rtol=rt)
                @test isapprox(B * transpose(A1), Bm * transpose(M1); rtol=rt)
                @test isapprox(B * A1', Bm * M1'; rtol=rt)
                @test isapprox(
                    transpose(bf) * transpose(A1), transpose(b) * transpose(M1); rtol=rt
                )
                @test isapprox(bf'A1', b'M1'; rtol=rt)
                @test isapprox(
                    transpose(B) * transpose(A1), transpose(Bm) * transpose(M1); rtol=rt
                )
                @test isapprox(B'A1', Bm'M1'; rtol=rt)
                if eltyB == elty1
                    S = similar(B)
                    for (X, RX) in
                        ((A1, M1), (adjoint(A1), M1'), (transpose(A1), transpose(M1))),
                        (Y, RY) in
                        ((B, Bm), (adjoint(B), Bm'), (transpose(B), transpose(Bm)))

                        @test isapprox(Matrix(Jabr.mul!(S, X, Y)), RX * RY; rtol=rt)
                        @test isapprox(
                            Matrix(LinearAlgebra.mul!(S, X, Y)), RX * RY; rtol=rt
                        )
                    end
                    B1 = vec(Bm[1, :])
                    B1f = tofam(fam, B1)
                    @test isapprox(Jabr.mul!(similar(B1f), A1, B1f), M1 * B1; rtol=rt)
                    @test isapprox(
                        Jabr.mul!(similar(B1f), adjoint(A1), B1f), M1' * B1; rtol=rt
                    )
                    @test isapprox(
                        Jabr.mul!(similar(B1f), transpose(A1), B1f),
                        transpose(M1) * B1;
                        rtol=rt,
                    )
                end
                # error handling
                Bmm, bm = tofam(fam, zeros(eltyB, n + 1, n + 1)),
                tofam(fam, zeros(eltyB, n + 1))
                for f in (identity, transpose, adjoint)
                    @test_throws DimensionMismatch Jabr.lmul!(f(A1), bm)
                    @test_throws DimensionMismatch Jabr.rmul!(Bmm, f(A1))
                    @test_throws DimensionMismatch f(A1) \ bm
                end
                # division
                @test isapprox(A1 \ bf, M1 \ b; rtol=rt)
                @test isapprox(A1 \ B, M1 \ Bm; rtol=rt)
                @test isapprox(transpose(A1) \ bf, transpose(M1) \ b; rtol=rt)
                @test isapprox(A1' \ bf, M1' \ b; rtol=rt)
                @test isapprox(transpose(A1) \ B, transpose(M1) \ Bm; rtol=rt)
                @test isapprox(A1' \ B, M1' \ Bm; rtol=rt)
                @test isapprox(A1 \ transpose(B), M1 \ transpose(Bm); rtol=rt)
                @test isapprox(A1 \ B', M1 \ Bm'; rtol=rt)
                @test isapprox(
                    transpose(A1) \ transpose(B), transpose(M1) \ transpose(Bm); rtol=rt
                )
                @test isapprox(A1' \ B', M1' \ Bm'; rtol=rt)
                @test isapprox(B / A1, Bm / M1; rtol=rt)
                @test isapprox(B / transpose(A1), Bm / transpose(M1); rtol=rt)
                @test isapprox(B / A1', Bm / M1'; rtol=rt)
                @test isapprox(transpose(B) / A1, transpose(Bm) / M1; rtol=rt)
                @test isapprox(B' / A1, Bm' / M1; rtol=rt)
                @test isapprox(
                    transpose(B) / transpose(A1), transpose(Bm) / transpose(M1); rtol=rt
                )
                @test isapprox(B' / A1', Bm' / M1'; rtol=rt)
            end
        end
    end
end

_misc() && @testset "rdiv! dimension checks (Float16 fallback)" begin
    n = 5
    A = rand(Float16, n, n)
    B = rand(Float16, n - 1, n - 1)
    for t in (LowerTriangular, UpperTriangular, UnitLowerTriangular, UnitUpperTriangular),
        f in (identity, adjoint, transpose)

        @test_throws DimensionMismatch Jabr.rdiv!(A, f(t(Jabr.Julia.ColMajorMatrix(B))))
    end
end

_misc() && @testset "adjoint/transpose triangular/vector multiplication" begin
    for elty in (Float64, ComplexF64), trity in (UpperTriangular, LowerTriangular), J in DENSE
        fam = famof(J)
        A1 = trity(J(rand(elty, 1, 1)))
        p1 = rand(elty, 1)
        b1 = tofam(fam, p1)
        A4 = trity(J(rand(elty, 4, 4)))
        p4 = rand(elty, 4)
        b4 = tofam(fam, p4)
        @test A1 * b1' ≈ Matrix(A1) * p1'
        @test_throws DimensionMismatch A4 * b4'
        @test A1 * transpose(b1) ≈ Matrix(A1) * transpose(p1)
        @test_throws DimensionMismatch A4 * transpose(b4)
        @test A1' * b1' ≈ Matrix(A1') * p1'
        @test_throws DimensionMismatch A4' * b4'
        @test transpose(A1) * transpose(b1) ≈ Matrix(transpose(A1)) * transpose(p1)
        @test_throws DimensionMismatch transpose(A4) * transpose(b4)
        @test b1' * transpose(A1) ≈ p1' * Matrix(transpose(A1))
        @test b4' * transpose(A4) ≈ p4' * Matrix(transpose(A4))
        @test transpose(b1) * A1' ≈ transpose(p1) * Matrix(A1')
        @test transpose(b4) * A4' ≈ transpose(p4) * Matrix(A4')
    end
end

# Issue 16196
@test UpperTriangular(Jabr.Julia.ColMajorMatrix(Matrix(1.0I, 3, 3))) \
      view(fill(1.0, 3), [1, 2, 3]) == fill(1.0, 3)

end # module
