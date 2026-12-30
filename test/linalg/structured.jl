# Products and solves with every operand kind Jabr understands, on both
# backends: dense layout matrices of both families and layouts, `Matrix`,
# strided views, `transpose`/`adjoint`/`conjview`, Jabr's views (`lower`,
# `unitupper`, `symmetric`, `hermitian`), LinearAlgebra's wrappers and their
# nestings (`Transpose(LowerTriangular(A))`, `Symmetric(adjoint(A))`,
# `LowerTriangular(Symmetric(A))`, ...), and the packed symmetric/Hermitian/
# triangular types. Every result is compared with dense `Matrix` arithmetic.

module TestJabrStructured

using Test, LinearAlgebra, Jabr
using Jabr: conjview, lower, upper, unitlower, unitupper, symmetric, hermitian

const ZIG = Jabr.Zig.isavailable(Float64) && Jabr.Zig.isavailable(ComplexF64)

# Zig operands combine only with Zig arrays: `zig(X)` tells whether `X` is on
# Zig, and `like(z, A)` converts a plain array `A` for operands on Zig (`z`).
zig(X) = Jabr._any_on_zig(X)
like(z::Bool, A::AbstractMatrix) = z ? Jabr.Zig.ColMajorMatrix(copy(A)) : copy(A)
like(z::Bool, x::AbstractVector) = z ? ZigVector(copy(x)) : copy(x)
# A LinearAlgebra structure wrapper around another one (e.g.
# `Symmetric(LowerTriangular(B))`): no Zig kernel takes it, so on Zig it
# throws instead of running a generic Julia loop.
const _LAStruct = Union{
    Symmetric,
    Hermitian,
    LowerTriangular,
    UpperTriangular,
    UnitLowerTriangular,
    UnitUpperTriangular,
}
function nested(X)
    return if X isa Union{Transpose,Adjoint}
        nested(parent(X))
    else
        X isa _LAStruct && parent(X) isa _LAStruct
    end
end

# Dense containers holding the same values as `M`.
function dense_bases(M::Matrix{T}) where {T}
    big = zeros(T, size(M, 1) + 2, size(M, 2) + 3)
    big[2:(end - 1), 3:(end - 1)] .= M
    bases = Any[
        M,
        Jabr.Julia.ColMajorMatrix(M),
        Jabr.Julia.RowMajorMatrix(M),
        view(big, 2:(size(M, 1) + 1), 3:(size(M, 2) + 2)),
    ]
    if ZIG
        push!(bases, Jabr.Zig.ColMajorMatrix(M), Jabr.Zig.RowMajorMatrix(M))
    end
    return bases
end

# Operands whose value is a function of `B` (a dense base).
function wrapped(B)
    return Any[
        B,
        transpose(B),
        adjoint(B),
        conjview(B),
        lower(B),
        unitupper(B),
        symmetric(B, :L),
        hermitian(B, :U),
        LowerTriangular(B),
        UnitUpperTriangular(B),
        Symmetric(B, :U),
        Hermitian(B, :L),
        UpperTriangular(transpose(B)),
        transpose(LowerTriangular(B)),
        adjoint(UpperTriangular(B)),
        Symmetric(adjoint(B), :L),
        Hermitian(transpose(B), :U),
        transpose(Symmetric(B)),
        adjoint(Hermitian(B)),
        LowerTriangular(Symmetric(B)),
        Symmetric(LowerTriangular(B), :L),
        UnitLowerTriangular(adjoint(B)),
        lower(transpose(B)),
        symmetric(adjoint(B), :U),
    ]
end

function packed(M::Matrix{T}) where {T}
    ops = Any[]
    fams = ZIG ? (Jabr.Julia, Jabr.Zig) : (Jabr.Julia,)
    for fam in fams, L in (ColMajor, RowMajor), up in (:U, :L)
        S = fam.PackedSymmetric(M; uplo=up, layout=L)
        H = fam.PackedHermitian(M; uplo=up, layout=L)
        Tr = fam.PackedTriangular(M; uplo=up, layout=L, unit=up === :L)
        append!(
            ops,
            Any[
                S,
                H,
                Tr,
                transpose(Tr),
                adjoint(Tr),
                conjview(S),
                adjoint(S),
                transpose(H),
                Transpose(Tr),
                Adjoint(H),
            ],
        )
    end
    return ops
end

# `f()` either matches `R` or throws an `ArgumentError`; never a wrong result.
function right_or_argerror(f, R, tol)
    return try
        isapprox(Matrix(f()), R; rtol=tol)
    catch e
        e isa ArgumentError || rethrow()
        true
    end
end

istri(X) = Jabr._kind(X) in (:tri, :ptri) && !(X isa Union{Symmetric,Hermitian})

const PORT = "structured"
# runtests.jl splits this port across CI jobs by element type; run directly,
# it covers every type.
_eltypes(Ts) = isdefined(Main, :jabr_eltypes) ? Main.jabr_eltypes(PORT, Ts) : Ts
_misc() = !isdefined(Main, :jabr_group) || Main.jabr_group(PORT * "-real")

@testset "structured operands: $T" for T in _eltypes((Float64, ComplexF64))
    n = 5
    tol = sqrt(eps(real(T))) * 10
    M1 = randn(T, n, n) + 3I
    M2 = randn(T, n, n) + 3I
    # Every wrapper appears with at least two different dense bases; the
    # full cross product would mostly measure compile time.
    lefts = Any[]
    bases1 = dense_bases(M1)
    for (k, B) in enumerate(bases1), (i, X) in enumerate(wrapped(B))
        (i + k) % 3 == 0 && push!(lefts, X)
    end
    append!(lefts, packed(M1)[1:2:end])
    rights = Any[]
    for (k, B) in enumerate(dense_bases(M2)[[1, 2, end]]), (i, X) in enumerate(wrapped(B))
        (i + k) % 6 == 0 && push!(rights, X)
    end
    append!(rights, packed(M2)[[1, 2, 3, 4, 13, 18]])
    outs = if ZIG
        (
            () -> zeros(T, n, n),
            () -> Jabr.Zig.RowMajorMatrix(zeros(T, n, n)),
            () -> Jabr.Julia.ColMajorMatrix(zeros(T, n, n)),
        )
    else
        (() -> zeros(T, n, n), () -> Jabr.Julia.RowMajorMatrix(zeros(T, n, n)))
    end
    α, β = T(2), T(1) / 3
    @testset "products" begin
        for X in lefts, Y in rights
            R = Matrix(X) * Matrix(Y)
            z = zig(X)
            if z != zig(Y)
                @test_throws ArgumentError Jabr.mul!(like(z, zeros(T, n, n)), X, Y)
                continue
            elseif z && (nested(X) || nested(Y))
                # No Zig kernel takes the nesting itself; with another
                # structured factor it may be materialized (a Zig copy).
                # Either way, never a wrong result.
                @test right_or_argerror(R, tol) do
                    Jabr.mul!(like(z, zeros(T, n, n)), X, Y)
                end
                # `*` runs on Jabr too, not LinearAlgebra's generic code.
                @test right_or_argerror(() -> X * Y, R, tol)
                continue
            end
            # When both factors are LinearAlgebra wrappers of non-Zig data,
            # `*` is LinearAlgebra's own method (some odd nestings fail there
            # even for plain matrices); `mul!` below still covers the pair.
            if z || !(
                parentmodule(typeof(X)) === LinearAlgebra &&
                parentmodule(typeof(Y)) === LinearAlgebra
            )
                @test isapprox(X * Y, R; rtol=tol)
            end
            for mk in outs
                C = mk()
                zig(C) == z || continue
                C0 = Matrix(C) .+ 1
                copyto!(C, C0)
                Jabr.mul!(C, X, Y, α, β)
                @test isapprox(Matrix(C), α * R + β * C0; rtol=tol)
            end
            C = like(z, zeros(T, n, n))
            LinearAlgebra.mul!(C, X, Y)
            @test isapprox(C, R; rtol=tol)
        end
    end
    @testset "matrix-vector" begin
        x = randn(T, n)
        for X in lefts
            xX = like(zig(X), x)
            if zig(X) && nested(X)
                @test_throws ArgumentError X * xX
                continue
            end
            @test isapprox(X * xX, Matrix(X) * x; rtol=tol)
            y = like(zig(X), zeros(T, n))
            Jabr.mul!(y, X, xX, α, false)
            @test isapprox(y, α * Matrix(X) * x; rtol=tol)
        end
    end
    @testset "triangular solves and in-place products" begin
        dense_rhs = [randn(T, n, 3), Jabr.Julia.RowMajorMatrix(randn(T, n, 3))]
        ZIG && push!(dense_rhs, Jabr.Zig.ColMajorMatrix(randn(T, n, 3)))
        for X in filter(istri, lefts), D in dense_rhs
            z = zig(X)
            zig(D) == z || continue
            if z && nested(X)
                @test_throws ArgumentError Jabr.ldiv!(X, copy(D))
                @test_throws ArgumentError Jabr.lmul!(X, copy(D))
                RX = Matrix(X)
                RD = Matrix(D)
                @test right_or_argerror(() -> X \ D, RX \ RD, tol)
                @test right_or_argerror(() -> transpose(D) / X, transpose(RD) / RX, tol)
                continue
            end
            RX = Matrix(X)
            RD = Matrix(D)
            @test isapprox(Matrix(X \ D), RX \ RD; rtol=tol)
            @test isapprox(Matrix(transpose(D) / X), transpose(RD) / RX; rtol=tol)
            @test isapprox(X \ like(z, RD[:, 1]), RX \ RD[:, 1]; rtol=tol)
            D2 = copy(D)
            Jabr.ldiv!(X, D2)
            @test isapprox(Matrix(D2), RX \ RD; rtol=tol)
            D2 = copy(D)
            Jabr.lmul!(X, D2)
            @test isapprox(Matrix(D2), RX * RD; rtol=tol)
            E = Matrix(transpose(RD))
            E2 = like(z, E)
            Jabr.rdiv!(E2, X)
            @test isapprox(E2, E / RX; rtol=tol)
            E2 = like(z, E)
            Jabr.rmul!(E2, X)
            @test isapprox(E2, E * RX; rtol=tol)
        end
    end
end

_misc() && @testset "packed types" begin
    for fam in (ZIG ? (Jabr.Julia, Jabr.Zig) : (Jabr.Julia,)), L in (ColMajor, RowMajor)
        A = randn(ComplexF64, 4, 4)
        H = fam.PackedHermitian(A; uplo=:L, layout=L)
        @test Matrix(H) == Matrix(Hermitian(A, :L))
        @test all(isreal, diag(H))
        @test length(storage(H)) == packedlength(4) == 10
        # zero-copy views and conversions
        v = collect(storage(H))
        H2 = fam.PackedHermitian(v, 4; uplo=:L, layout=L)
        @test H2 == H
        v[1] = 100
        @test H2[1, 1] == 100
        other = fam === Jabr.Julia ? Jabr.Zig : Jabr.Julia
        if ZIG
            H3 = other.PackedHermitian(H2)
            @test H3.mem === H2.mem
        end
        @test transpose(transpose(H)) == H
        @test transpose(H).mem === H.mem
        @test_throws ArgumentError (H[1, 4] = 1)
        H[4, 1] = 2 + im
        @test H[1, 4] == 2 - im
        Tr = fam.PackedTriangular(A; uplo=:U, layout=L, unit=true)
        @test Tr[2, 2] == 1 && Tr[2, 1] == 0
        @test_throws ArgumentError (Tr[1, 1] = 3)
        # rank updates
        for P in (
            fam.PackedSymmetric(A; uplo=:U, layout=L),
            fam.PackedHermitian(A; uplo=:U, layout=L),
        )
            x = randn(ComplexF64, 4)
            y = randn(ComplexF64, 4)
            z = fam === Jabr.Zig
            fam === Jabr.Zig && @test_throws ArgumentError rankupdate!(P, x, 0.5)
            R = Matrix(P)
            herm = P isa Jabr.AbstractPackedHermitian
            rankupdate!(P, like(z, x), 0.5)
            @test Matrix(P) ≈ R + 0.5 * x * (herm ? x' : transpose(x))
            R = Matrix(P)
            rankupdate!(P, like(z, x), like(z, y), 2 - im)
            @test Matrix(P) ≈
                R +
                  (2 - im) * x * (herm ? y' : transpose(y)) +
                  (herm ? conj(2 - im) : (2 - im)) * y * (herm ? x' : transpose(x))
        end
    end
    @test_throws ArgumentError Jabr.Zig.PackedSymmetric(rand(Int, 3, 3))
    @test_throws DimensionMismatch PackedSymmetric(rand(3), 3)
end

# A triangular wrapper around the opposite triangle is diagonal, not a
# triangular operand: Jabr throws rather than use either triangle.
_misc() && @testset "opposite-triangle nesting" begin
    fams = ZIG ? (Jabr.Julia, Jabr.Zig) : (Jabr.Julia,)
    for fam in fams
        A = fam.ColMajorMatrix(randn(4, 4) + 4I)
        B = fam.ColMajorMatrix(randn(4, 4))
        for X in (
            UpperTriangular(LowerTriangular(A)),
            UnitLowerTriangular(UpperTriangular(A)),
            LowerTriangular(transpose(LowerTriangular(A))),
            upper(lower(A)),
            UpperTriangular(unitlower(A)),
        )
            @test_throws ArgumentError X * B
            @test_throws ArgumentError Jabr.lmul!(X, copy(B))
            if fam === Jabr.Zig || X isa Jabr.TriangularView
                @test_throws ArgumentError X \ B
            else
                # LinearAlgebra's own `\` for its nesting of a Julia matrix.
                @test Matrix(X \ B) ≈ Matrix(X) \ Matrix(B)
            end
        end
        # Same-triangle nestings are fine.
        for X in (
            UpperTriangular(UnitUpperTriangular(A)),
            LowerTriangular(transpose(UpperTriangular(A))),
            upper(UpperTriangular(A)),
        )
            @test Matrix(X * B) ≈ Matrix(X) * Matrix(B)
            @test Matrix(X \ B) ≈ Matrix(X) \ Matrix(B)
        end
    end
end

# `*`, `\` and `/` with a LinearAlgebra wrapper (nested up to three deep) of
# Zig data, a non-strided view of a Zig matrix, or bare Zig data, on either
# side, dispatch to Jabr, never to LinearAlgebra's generic methods, and
# without ambiguities. (Not covered by
# `detect_ambiguities`, which misses some of these.)
ZIG &&
    _misc() &&
    @testset "LinearAlgebra wrappers of Zig matrices dispatch to Jabr" begin
        Z = Jabr.Zig.ColMajorMatrix(randn(4, 4) + 4I)
        ws = (
            UpperTriangular,
            LowerTriangular,
            UnitUpperTriangular,
            UnitLowerTriangular,
            Symmetric,
            Hermitian,
            Transpose,
            Adjoint,
        )
        # Each wrapper over each kind of Zig data, every pair of wrappers over a
        # Zig matrix, and some three-deep nestings.
        As = Any[view(Z, [2, 1, 3, 4], :)]
        Pk = Jabr.Zig.PackedHermitian(randn(4, 4); uplo=:L)
        for b in (Z, symmetric(Z), view(Z, [2, 1, 3, 4], :), Pk), w in ws
            push!(As, w(b))
        end
        for w1 in ws, w2 in ws
            push!(As, w2(w1(Z)))
        end
        for w in ws
            push!(As, Transpose(LowerTriangular(w(Z))), Symmetric(Adjoint(w(Z))))
        end
        P = randn(4, 4)
        Bs = Any[
            Z,
            ZigVector(randn(4)),
            P,
            randn(4),
            UpperTriangular(Z),
            Symmetric(LowerTriangular(Z)),
            Bidiagonal(randn(4), randn(3), :U),
            UpperHessenberg(P),
            Diagonal(randn(4)),
            Tridiagonal(P),
            UpperTriangular(P),
            UnitLowerTriangular(P),
            Symmetric(P),
            Transpose(P),
            Jabr.Julia.ColMajorMatrix(P),
            transpose(randn(4)),
            randn(4)',
            # Bare Zig data and LinearAlgebra's other structured operands,
            # each on either side.
            upper(Z),
            Pk,
            Jabr.Zig.RowMajorMatrix(P),
            SymTridiagonal(randn(4), randn(3)),
            Hermitian(P),
            Adjoint(P),
            Transpose(Bidiagonal(randn(4), randn(3), :L)),
            Adjoint(Tridiagonal(P)),
            upper(Jabr.Julia.ColMajorMatrix(P)),
            UpperTriangular(Jabr.Julia.ColMajorMatrix(P)),
            Symmetric(Jabr.Julia.ColMajorMatrix(P)),
        ]
        ours(m) =
            m !== nothing &&
            m.module in (Jabr, Base.get_extension(Jabr, :JabrLinearAlgebraExt))
        bad = String[]
        for A in As, B in Bs, f in (\, *, /), args in ((A, B), (B, A))
            # `raise=false`: `nothing` for an ambiguity, without building the
            # (slow, with these signatures) error message.
            mm = Base._which(Base.signature_type(f, map(typeof, args)); raise=false)
            m = mm === nothing ? nothing : mm.method
            ours(m) || push!(
                bad,
                string(
                    f, map(typeof, args), " => ", m === nothing ? "ambiguous" : m.module
                ),
            )
        end
        @test isempty(bad)
        isempty(bad) || foreach(println, first(bad, 10))
        # The case that used to run LinearAlgebra's generic code.
        S = LowerTriangular(Symmetric(Z))
        @test_throws ArgumentError S \ Jabr.Zig.ColMajorMatrix(randn(4, 2))
        # Dense right division with a non-triangular wrapper stays on Zig.
        B = Jabr.Zig.ColMajorMatrix(randn(3, 4))
        X = B / Symmetric(Z)
        @test Jabr._on_zig(X)
        @test Matrix(X) ≈ Matrix(B) / Symmetric(Matrix(Z))
    end

# `B / A` with a non-triangular `A` is solved densely; the result has `B`'s
# family and layout.
_misc() && @testset "dense right division" begin
    fams = ZIG ? (Jabr.Julia, Jabr.Zig) : (Jabr.Julia,)
    for fam in fams, Bmk in (fam.ColMajorMatrix, fam.RowMajorMatrix)
        M = randn(4, 4) + 4I
        S = M + M'
        A = fam.ColMajorMatrix(M)
        AS = fam.ColMajorMatrix(S)
        Bm = randn(3, 4)
        B = Bmk(Bm)
        for (X, R) in (
            (A, M),
            (transpose(A), transpose(M)),
            (symmetric(AS), S),
            (Symmetric(AS), S),
            (Hermitian(A, :L), Hermitian(M, :L)),
        )
            Y = B / X
            @test Matrix(Y) ≈ Bm / Matrix(R)
            # LinearAlgebra's wrappers of Julia matrices keep LinearAlgebra's
            # own `/`.
            if fam === Jabr.Zig || !(X isa Union{Symmetric,Hermitian})
                @test typeof(Y) == typeof(B)
            end
        end
        @test_throws DimensionMismatch Bmk(randn(3, 5)) / A
    end
end

_misc() && @testset "no method ambiguities with LinearAlgebra" begin
    @test isempty(Test.detect_ambiguities(Jabr, LinearAlgebra; recursive=true))
end

end # module
