# Products and solves with every operand kind Jabr understands, on both
# backends: dense layout matrices of both families and layouts, `Matrix`,
# strided views, `transpose`/`adjoint`/`conjview`, Jabr's views (`lower`,
# `unitupper`, `symmetric`, `hermitian`), LinearAlgebra's wrappers and their
# nestings (`Transpose(LowerTriangular(A))`, `Symmetric(adjoint(A))`,
# `LowerTriangular(Symmetric(A))`, ...), and the packed symmetric/Hermitian/
# triangular types. Every result is compared with dense `Matrix` arithmetic.

module TestJabrStructured

using Test, LinearAlgebra, SparseArrays, Jabr
using Jabr: conjview, lower, upper, unitlower, unitupper, symmetric, hermitian

const ZIG = Jabr.Zig.isavailable(Float64) && Jabr.Zig.isavailable(ComplexF64)
# The real-valued Zig tests need only Float64.
const ZIG64 = Jabr.Zig.isavailable(Float64)

# Zig operands combine only with Zig arrays: `zig(X)` tells whether `X` is on
# Zig, and `like(z, A)` converts a plain array `A` for operands on Zig (`z`).
zig(X) = Jabr._any_on_zig(X)
like(z::Bool, A::AbstractMatrix) = z ? Jabr.Zig.ColMajorMatrix(copy(A)) : copy(A)
like(z::Bool, x::AbstractVector) = z ? ZigVector(copy(x)) : copy(x)
# A structure wrapper around another one (e.g. `Symmetric(LowerTriangular(B))`,
# which on Zig data is `symmetric(lower(B))`): no Zig kernel takes it, so on
# Zig it throws instead of running a generic Julia loop.
const _Struct = Union{
    Symmetric,
    Hermitian,
    LowerTriangular,
    UpperTriangular,
    UnitLowerTriangular,
    UnitUpperTriangular,
    Jabr.TriangularView,
    Jabr.SymmetricView,
    Jabr.HermitianView,
}
function nested(X)
    return if X isa Union{Transpose,Adjoint,Jabr.ConjView}
        nested(parent(X))
    else
        X isa _Struct && parent(X) isa _Struct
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
    fams = ZIG64 ? (Jabr.Julia, Jabr.Zig) : (Jabr.Julia,)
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

# LinearAlgebra's wrapper constructors on Zig data give Jabr views, at any
# nesting depth, so no LinearAlgebra wrapper ever holds Zig data (where
# LinearAlgebra's generic code would run on it). Wrappers of other data are
# LinearAlgebra's.
const _LAWrap = Union{
    Symmetric,
    Hermitian,
    LowerTriangular,
    UpperTriangular,
    UnitLowerTriangular,
    UnitUpperTriangular,
    Transpose,
    Adjoint,
}
function la_wrapped(X)
    X isa _LAWrap && return true
    X isa Union{Jabr.ConjView,Jabr.TriangularView,Jabr.SymmetricView,Jabr.HermitianView} &&
        return la_wrapped(parent(X))
    return false
end

ZIG64 &&
    _misc() &&
    @testset "LinearAlgebra wrappers of Zig data are Jabr views" begin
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
            transpose,
            adjoint,
        )
        Pk = Jabr.Zig.PackedHermitian(randn(4, 4); uplo=:L)
        V = view(Z, [2, 1, 3, 4], :)
        bad = String[]
        for b in (Z, Jabr.Zig.RowMajorMatrix(randn(4, 4)), symmetric(Z), V, Pk),
            w1 in ws, w2 in ws,
            w3 in ws

            X = w3(w2(w1(b)))
            (la_wrapped(X) || !Jabr._on_zig(X)) && push!(bad, string(typeof(X)))
        end
        @test isempty(bad)
        isempty(bad) || foreach(println, first(bad, 10))
        @test UpperTriangular(Z) === upper(Z)
        @test Symmetric(Z, :L) isa Jabr.SymmetricView
        @test LowerTriangular(Symmetric(Z)) isa Jabr.TriangularView
        @test transpose(V) isa SubArray && Matrix(transpose(V)) == transpose(Matrix(V))
        @test Matrix(adjoint(V)) == adjoint(Matrix(V))
        # Other data keeps LinearAlgebra's wrappers.
        J = Jabr.Julia.ColMajorMatrix(randn(4, 4))
        @test UpperTriangular(J) isa UpperTriangular
        @test Symmetric(upper(J)) isa Symmetric
        @test Transpose(upper(J)) isa Transpose
        # The case that used to run LinearAlgebra's generic code.
        @test_throws ArgumentError LowerTriangular(Symmetric(Z)) \
            Jabr.Zig.ColMajorMatrix(randn(4, 2))
        B = Jabr.Zig.ColMajorMatrix(randn(3, 4))
        X = B / Symmetric(Z)
        @test X isa Jabr.Zig.LayoutMatrix
        @test Matrix(X) ≈ Matrix(B) / Symmetric(Matrix(Z))
    end

# Zig data (and Jabr views of it, nested up to three deep) on either side of `*`, `\`
# and `/` dispatches to Jabr, never to LinearAlgebra's generic methods, and
# without ambiguities. (`detect_ambiguities` misses some of these.)
ZIG64 &&
    _misc() &&
    @testset "Zig data on either side dispatches to Jabr" begin
        Z = Jabr.Zig.ColMajorMatrix(randn(4, 4) + 4I)
        Pk = Jabr.Zig.PackedHermitian(randn(4, 4); uplo=:L)
        V = view(Z, [2, 1, 3, 4], :)
        As = Any[
            Z,
            Jabr.Zig.RowMajorMatrix(randn(4, 4)),
            Pk,
            V,
            upper(Z),
            UpperTriangular(Z),
            Symmetric(Z),
            Hermitian(V),
            transpose(V),
            LowerTriangular(Symmetric(Z)),
            Symmetric(LowerTriangular(transpose(Z))),
            UnitUpperTriangular(Symmetric(LowerTriangular(Z))),
            Adjoint(Symmetric(Pk)),
        ]
        P = randn(4, 4)
        J = Jabr.Julia.ColMajorMatrix(P)
        Bd = Bidiagonal(randn(4), randn(3), :U)
        Td = Tridiagonal(P)
        Bs = Any[
            Z,
            ZigVector(randn(4)),
            P,
            randn(4),
            upper(Z),
            Bd,
            UpperHessenberg(P),
            Diagonal(randn(4)),
            Td,
            SymTridiagonal(randn(4), randn(3)),
            UpperTriangular(P),
            UnitUpperTriangular(P),
            LowerTriangular(P),
            UnitLowerTriangular(P),
            Symmetric(P),
            Hermitian(P),
            Transpose(P),
            Adjoint(P),
            Transpose(Bd),
            Adjoint(Bd),
            Transpose(Td),
            Adjoint(Td),
            J,
            upper(J),
            UpperTriangular(J),
            Symmetric(J),
            transpose(randn(4)),
            randn(4)',
            Pk,
            V,
        ]
        ext = Base.get_extension(Jabr, :JabrLinearAlgebraExt)
        bad = String[]
        for A in As, B in Bs, f in (\, *, /), args in ((A, B), (B, A))
            # A vector on the left of `\` or as the divisor of `/` is
            # LinearAlgebra's least-squares solve, which runs through Jabr's
            # products.
            f === (\) && args[1] isa AbstractVector && continue
            f === (/) && args[2] isa AbstractVector && continue
            # `raise=false`: `nothing` for an ambiguity.
            mm = Base._which(Base.signature_type(f, map(typeof, args)); raise=false)
            ok = mm !== nothing && mm.method.module in (Jabr, ext)
            ok || push!(
                bad,
                string(
                    f,
                    map(typeof, args),
                    " => ",
                    mm === nothing ? "ambiguous" : mm.method.module,
                ),
            )
        end
        @test isempty(bad)
        isempty(bad) || foreach(println, first(bad, 10))
        # With SparseArrays loaded too.
        S = sprand(4, 4, 0.5) + I
        for A in As,
            B in (S, transpose(S), adjoint(S), UpperTriangular(S), Symmetric(S)),
            f in (\, *, /),
            args in ((A, B), (B, A))

            @test Base._which(Base.signature_type(f, map(typeof, args)); raise=false) !==
                nothing
        end
        @test_throws ArgumentError S \ Z
    end

# `B / A` with a non-triangular `A` is solved densely; the result has `B`'s
# family and layout.
_misc() && @testset "dense right division" begin
    fams = ZIG64 ? (Jabr.Julia, Jabr.Zig) : (Jabr.Julia,)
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
            @test typeof(Y) == typeof(B)
            Bt = Bmk(Matrix(transpose(Bm)))
            @test Matrix(X \ Bt) ≈ Matrix(R) \ Matrix(Bt)
        end
        @test_throws DimensionMismatch Bmk(randn(3, 5)) / A
        # No least-squares `/`.
        @test_throws DimensionMismatch Bmk(randn(3, 4)) / fam.ColMajorMatrix(randn(4, 1))
    end
end

ZIG64 &&
    _misc() &&
    @testset "LinearAlgebra on Zig data: constructors, numerics, vectors" begin
        M = randn(4, 4)
        Z = Jabr.Zig.ColMajorMatrix(M * M' + 4I)
        # Wrapping a view in its own kind returns it, as in LinearAlgebra.
        @test Hermitian(Hermitian(Z)) === Hermitian(Z)
        @test Symmetric(Symmetric(Z, :L)) === Symmetric(Z, :L)
        @test UpperTriangular(UpperTriangular(Z)) === upper(Z)
        @test UnitLowerTriangular(unitlower(Z)) === unitlower(Z)
        @test_throws ArgumentError Symmetric(symmetric(Z, :L), :U)
        # LinearAlgebra's factorizations and matrix functions would run
        # generic Julia code on Zig data, so they throw (and don't loop on
        # `Hermitian(A)` being a Jabr view).
        for X in (Z, Symmetric(Z), Hermitian(Z), UpperTriangular(Z), transpose(Z)),
            f in (
                factorize,
                cholesky,
                lu,
                qr,
                bunchkaufman,
                eigen,
                eigvals,
                svd,
                inv,
                det,
                logdet,
                isposdef,
                exp,
                log,
                sqrt,
                opnorm,
                A -> A^0.5,
                A -> A^(1 // 2),
                A -> cholesky(A, NoPivot()),
                A -> cholesky(A, RowMaximum()),
                A -> lu(A, NoPivot()),
                A -> qr(A, ColumnNorm()),
            )

            @test_throws ArgumentError f(X)
        end
        # Zig data second (`eigen(A, B)`), or solved with LinearAlgebra's
        # factorizations.
        P = Matrix(Z)
        for f in (
            () -> eigen(P, Z),
            () -> eigvals(Z, Z),
            () -> lu(P) \ Z,
            () -> cholesky(P)' \ Z,
            () -> qr(P) \ ZigVector(randn(4)),
            () -> Z / lu(P),
        )
            @test_throws ArgumentError f()
        end
        @test_throws r"Jabr.ldlt" ldlt(Z)
        # Cross-kind and packed wrappers unwrap as in LinearAlgebra.
        @test Symmetric(Hermitian(Z, :L)) === symmetric(Z, :L)
        @test Hermitian(Symmetric(Z, :L)) === hermitian(Z, :L)
        @test Matrix(Symmetric(Hermitian(Z, :L)) * Z) ≈ Symmetric(P, :L) * P
        @test_throws ArgumentError Hermitian(Symmetric(Z, :L), :U)
        PU = Jabr.Zig.PackedTriangular(triu(P); uplo=:U)
        @test UpperTriangular(PU) === PU
        @test Matrix(UpperTriangular(PU) * Z) ≈ triu(P) * P
        Pk = Jabr.Zig.PackedHermitian(P; uplo=:L)
        @test Hermitian(Pk) === Pk
        PS = Jabr.Zig.PackedSymmetric(P; uplo=:L)
        @test Hermitian(PS) isa Jabr.Zig.PackedHermitian
        @test Matrix(Hermitian(PS) * Z) ≈ P * P
        @test Matrix(Symmetric(Pk) * Z) ≈ P * P
        @test Matrix(Hermitian(Pk) * Z) ≈ P * P
        # A Zig row vector divided by a LinearAlgebra factorization.
        @test_throws ArgumentError ZigVector(randn(4))' / lu(P)
        @test_throws ArgumentError transpose(ZigVector(randn(4))) / cholesky(P)
        @test_throws r"`lu`" lu(Z, RowMaximum())
        @test_throws r"`qr`" qr(Z, NoPivot())
        # Least squares by a vector would run LinearAlgebra's generic QR.
        @test_throws ArgumentError Jabr.Zig.ColMajorMatrix(randn(3, 1)) /
            ZigVector(randn(4))
        @test_throws ArgumentError ZigVector(randn(4))' \
            Jabr.Zig.ColMajorMatrix(randn(1, 3))
        # Two-matrix forms with one Zig matrix: an ArgumentError, no ambiguity.
        As = Any[P, Z, Symmetric(P), Diagonal(P), upper(Z)]
        Jabr.Zig.isavailable(Float32) && push!(As, Jabr.Zig.ColMajorMatrix(Float32.(P)))
        for f in (svd, svdvals, eigen, eigvals, schur), a in As, b in As
            @test Base._which(
                Base.signature_type(f, (typeof(a), typeof(b))); raise=false
            ) !== nothing
            (Jabr._zigtype(typeof(a)) || Jabr._zigtype(typeof(b))) &&
                @test_throws ArgumentError f(a, b)
        end
        @test Jabr.cholesky(Z) isa Jabr.CholeskyFactor
        # A LinearAlgebra factorization solving a Jabr view of other data.
        J = Jabr.Julia.ColMajorMatrix(P)
        @test lu(P) \ upper(J) ≈ P \ UpperTriangular(P)
        @test Z^2 isa Jabr.Zig.LayoutMatrix && Matrix(Z^2) ≈ Matrix(Z)^2
        @test Z^2.0 isa Jabr.Zig.LayoutMatrix && Matrix(Z^2.0) ≈ Matrix(Z)^2
        @test_throws r"`inv`" Z^(-1)
        @test_throws ArgumentError 2^Z
        @test_throws ArgumentError ℯ^Z
        # Transposes of views of Zig matrices, of any index shape.
        Zr = Jabr.Zig.ColMajorMatrix(reshape(1.0:16, 4, 4))
        Mr = Matrix(Zr)
        for idx in (
            ([2, 1, 3], [4, 1]),
            (1, [1 2; 3 4]),
            ([1 2; 3 4], 2),
            (
                [
                    CartesianIndex(1, 1) CartesianIndex(2, 3);
                    CartesianIndex(4, 2) CartesianIndex(3, 3)
                ],
            ),
            ([1 6; 11 16],),
        )
            V = view(Zr, idx...)
            @test Matrix(transpose(V)) == transpose(Mr[idx...])
            @test Matrix(adjoint(V)) == adjoint(Mr[idx...])
        end
        @test Matrix(transpose(view(Zr, :, :, 1))) == transpose(Mr)
        # `Symmetric(A)` of a view of other data: LinearAlgebra's `:U`.
        Jc = Jabr.Julia.ColMajorMatrix([1 2 - 3im; 5 + 7im 4])
        @test Symmetric(hermitian(Jc, :L)).uplo == 'U'
        # Other data keeps LinearAlgebra's.
        @test cholesky(Matrix(Z)) isa Cholesky
        # A Zig vector on the right of `\` (or `x' / B`) runs on Jabr: it
        # throws unless the divisor is on Zig.
        zv = ZigVector(randn(4))
        S = sparse(P)
        for B in (P, Symmetric(P), Tridiagonal(P), UpperTriangular(P), Diagonal(P), S)
            @test_throws ArgumentError B \ zv
        end
        @test_throws ArgumentError zv' / P
        @test Z \ zv isa Jabr.Zig.LayoutVector
        @test Vector(Z \ zv) ≈ P \ Vector(zv)
        # `x * A` takes `A`'s layout.
        R = zv * Jabr.Zig.ColMajorMatrix(randn(1, 4))
        @test R isa Jabr.Zig.LayoutMatrix{Float64,Jabr.ColMajor}
        # No ambiguities (`detect_ambiguities` misses some).
        for (f, args) in (
            (^, (Z, 0.5)),
            (^, (Z, 2)),
            (^, (Z, 1 // 2)),
            (cholesky, (Z, NoPivot())),
            (lu, (Z, RowMaximum())),
            (qr, (Z, ColumnNorm())),
            (\, (S, zv)),
            (\, (Diagonal(P), zv)),
        )
            @test Base._which(Base.signature_type(f, map(typeof, args)); raise=false) !==
                nothing
        end
    end

# `Symmetric` of a complex Hermitian Zig matrix checks the stored diagonal, as
# LinearAlgebra does.
ZIG &&
    _misc() &&
    @testset "complex cross-kind wrappers of Zig data" begin
        C = ComplexF64[1 + 1im 2; 3 4]
        Zc = Jabr.Zig.ColMajorMatrix(C)
        @test_throws ArgumentError Symmetric(Hermitian(Zc))
        @test_throws ArgumentError Symmetric(Jabr.Zig.PackedHermitian(C; uplo=:U))
        Zr = Jabr.Zig.ColMajorMatrix(ComplexF64[1 2 + 1im; 3 4])
        @test Symmetric(Hermitian(Zr)) === symmetric(Zr, :U)
    end

# LinearAlgebra's factorizations and matrix functions throw on every Jabr
# matrix (either family, packed, Jabr views of any data): Jabr matrices use
# Jabr's methods. Plain matrices keep LinearAlgebra's.
_misc() && @testset "LinearAlgebra numerics on Jabr matrices" begin
    M = randn(4, 4)
    P = M * M' + 4I
    J = Jabr.Julia.ColMajorMatrix(P)
    for X in (
            J,
            Jabr.Julia.RowMajorMatrix(P),
            PackedSymmetric(P; uplo=:L),
            upper(J),
            symmetric(J),
            hermitian(J, :L),
            conjview(J),
            upper(P),
            symmetric(P),
        ),
        f in (
            cholesky,
            lu,
            qr,
            ldlt,
            bunchkaufman,
            factorize,
            eigen,
            eigvals,
            svd,
            inv,
            det,
            logdet,
            isposdef,
            opnorm,
            cond,
            exp,
            sqrt,
            cos,
            A -> A^0.5,
            A -> A^(-1),
            A -> lu(A, RowMaximum()),
            A -> qr(A, NoPivot()),
            A -> eigen(A, Diagonal(P)),
            A -> eigen(Diagonal(P), A),
            A -> svd(P, A),
        )

        @test_throws ArgumentError f(X)
    end
    # LinearAlgebra's wrappers of Julia-family matrices too (its methods
    # specialized on `Symmetric`/`UpperTriangular`/... would otherwise run
    # its generic code on them, or give a `MethodError`).
    Jc = Jabr.Julia.ColMajorMatrix(ComplexF64.(P))
    for X in (
            Symmetric(J),
            Hermitian(J, :L),
            Hermitian(Jc),
            Symmetric(upper(J)),
            UpperTriangular(J),
            UnitLowerTriangular(Jc),
            LowerTriangular(Symmetric(J)),
        ),
        f in (
            cholesky,
            bunchkaufman,
            factorize,
            eigen,
            eigvals,
            eigvecs,
            svd,
            inv,
            det,
            logdet,
            logabsdet,
            isposdef,
            sqrt,
            cis,
            A -> A^0.5,
            A -> A^(-1),
            A -> cholesky(A, RowMaximum()),
            A -> eigen(A, Diagonal(P)),
        )

        @test_throws ArgumentError f(X)
    end
    @test_throws ArgumentError eigvals(Symmetric(J), 1:2)
    @test_throws ArgumentError eigvals(Hermitian(Jc), 0.0, 1.0)
    @test_throws r"Jabr.cholesky" cholesky(Symmetric(J))
    @test Jabr.cholesky(Symmetric(J)) isa Jabr.CholeskyFactor
    @test_throws r"Jabr.cholesky" cholesky(J)
    @test_throws r"Jabr.lu" lu(upper(J))
    # Jabr's own factorizations.
    @test Jabr.cholesky(J) isa Jabr.CholeskyFactor
    @test Jabr.lu(J) isa Jabr.LUFactor
    # Non-negative integer powers are products (Jabr's `*`).
    Ji = Jabr.Julia.ColMajorMatrix([1 1; 1 0])
    @test Matrix(symmetric(Ji)^3) == [1 1; 1 0]^3
    @test Matrix(J^2.0) ≈ P^2
    # Plain matrices keep LinearAlgebra's.
    @test cholesky(P) isa Cholesky
    @test inv(Symmetric(P)) ≈ inv(P)
    @test eigen(UpperTriangular(P), Diagonal(P)) isa GeneralizedEigen
end

# Other packages' matrices, vectors and factorizations keep their methods
# with Jabr views of other data (the Zig-data methods don't cover these).
struct OtherM <: AbstractMatrix{Float64}
    a::Matrix{Float64}
end
Base.size(m::OtherM) = size(m.a)
Base.getindex(m::OtherM, i::Int, j::Int) = m.a[i, j]
Base.:\(A::OtherM, B::AbstractMatrix) = A.a \ Matrix(B)
Base.:/(B::AbstractMatrix, A::OtherM) = Matrix(B) / A.a
struct OtherV <: AbstractVector{Float64}
    a::Vector{Float64}
end
Base.size(v::OtherV) = size(v.a)
Base.getindex(v::OtherV, i::Int) = v.a[i]
Base.:*(x::OtherV, B::AbstractMatrix) = reshape(x.a, :, 1) * Matrix(B)
struct OtherF <: LinearAlgebra.Factorization{Float64}
    a::Matrix{Float64}
end
Base.:\(F::OtherF, B::AbstractMatrix) = F.a \ Matrix(B)

_misc() && @testset "other packages' types with Jabr views" begin
    M = randn(4, 4) + 4I
    J = Jabr.Julia.ColMajorMatrix(M)
    @test OtherM(M) \ symmetric(J) ≈ M \ Symmetric(M)
    @test symmetric(J) / OtherM(M) ≈ Symmetric(M) / M
    @test OtherF(M) \ upper(J) ≈ M \ UpperTriangular(M)
    @test OtherV(randn(2)) * Jabr.Julia.ColMajorMatrix(randn(1, 3)) isa Matrix
    if ZIG64
        # Zig vectors and 1-D views of Zig data next to other data throw.
        P = randn(4, 4) + 4I
        zv = ZigVector(randn(4))
        for x in (
            zv,
            view(zv, 1:4),
            view(zv, [2, 1, 3, 4]),
            view(Jabr.Zig.ColMajorMatrix(P), :, 1),
        )
            @test_throws ArgumentError P \ x
            @test_throws ArgumentError Symmetric(P) \ x
        end
        @test_throws ArgumentError ZigVector(randn(3)) / fill(2.0, 1, 1)
        @test_throws ArgumentError ZigVector(randn(3)) / Diagonal([2.0])
    end
end

_misc() && @testset "no method ambiguities with LinearAlgebra" begin
    amb = Test.detect_ambiguities(Jabr, LinearAlgebra, SparseArrays; recursive=true)
    # The stand-in types above are ambiguous with LinearAlgebra on their own.
    @test isempty(filter(p -> all(m -> m.module !== @__MODULE__, p), amb))
end

end # module
