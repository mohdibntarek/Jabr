# Dense spectral decompositions: symmetric/Hermitian and general eigenvalue
# decompositions, SVD, users' eigenvalues/singular values only, both matrix
# families and all supported single/double real/complex types.

module TestJabrSpectral

using Test, Jabr
using LinearAlgebra: LinearAlgebra
using Jabr: Julia, Zig

const ZIG = Zig.isavailable()
const FAMILIES = ZIG ? (Julia, Zig) : (Julia,)

function spec_data(::Type{T}, m::Int, n::Int, seed::Real=1.0) where {T}
    return [
        T(
            sin(1.7 * (i + 3j) + 0.31 * i * j + seed) +
            0.7 * cos(0.43 * i * i - 0.27 * j * j + 0.11 * i * j + 2seed) +
            (
                if T <: Complex
                    im * (
                        cos(0.9 * (i + 2j) - 1.1 * seed) +
                        0.5 * sin(0.17 * i * j + 0.3 * i - 0.5 * j)
                    )
                else
                    0.0
                end
            ),
        ) for i in 1:m, j in 1:n
    ]
end

spec_eye(::Type{T}, n::Int) where {T} = T[i == j ? one(T) : zero(T) for i in 1:n, j in 1:n]
spec_tol(::Type{T}) where {T} =
    if (T === Float64 || T === ComplexF64)
        1e-9
    elseif (T === Float32 || T === ComplexF32)
        2e-3
    else
        5e-3
    end

function spec_wrap(fam::Module, A::AbstractMatrix; rowmajor::Bool=false)
    if rowmajor
        return fam.RowMajorMatrix(vec(permutedims(Matrix(A))), size(A)...)
    end
    return fam.ColMajorMatrix(colmajor(Matrix(A)))
end

function spec_set_matches(a, b, tol)
    length(a) == length(b) || return false
    used = falses(length(b))
    for x in a
        best = 0
        bestd = Inf
        for j in eachindex(b)
            used[j] && continue
            d = abs(x - b[j])
            if d < bestd
                bestd = d
                best = j
            end
        end
        best == 0 && return false
        bestd <= tol * max(1, abs(x)) || return false
        used[best] = true
    end
    return true
end

@testset "Hermitian eigen ($fam)" for fam in FAMILIES
    for T in (Float64, Float32, ComplexF64, ComplexF32)
        tol = spec_tol(T)
        for n in (1, 2, 5, 20)
            A = spec_data(T, n, n, 1.5)
            H = A + A' + T(0.5) * spec_eye(T, n)
            M = spec_wrap(fam, H)
            F = Jabr.eigen(M; hermitian=true)
            vals = F.values
            vecs = Matrix(F.vectors)
            @test eltype(F) === T
            @test size(F) == (n, n)
            @test Jabr.issuccess(F)
            @test issorted(vals)
            @test maximum(abs.(vecs * LinearAlgebra.Diagonal(vals) * vecs' .- H)) <
                tol * max(1, LinearAlgebra.norm(H))
            @test maximum(abs.(vecs' * vecs .- spec_eye(T, n))) < tol * max(1, n)
            ref = LinearAlgebra.eigen(LinearAlgebra.Hermitian(copy(H)))
            @test isapprox(sort(vals), sort(ref.values); rtol=2e-4, atol=tol)
            @test isapprox(Jabr.eigvals(M; hermitian=true), vals; rtol=2e-4, atol=tol)
            if n <= 5
                @test maximum(abs.(Matrix(F) .- H)) < tol * max(1, LinearAlgebra.norm(H))
            end
        end
        # Lower-triangle input and explicit uplo.
        n = 6
        A = spec_data(T, n, n, 2.5)
        H = A + A' + T(0.25) * spec_eye(T, n)
        M = spec_wrap(fam, H)
        SymWrap = T <: Complex ? LinearAlgebra.Hermitian : LinearAlgebra.Symmetric
        Fl = Jabr.eigen(SymWrap(M, :L); uplo=:L)
        Fu = Jabr.eigen(SymWrap(M, :U); uplo=:U)
        @test isapprox(sort(Fl.values), sort(Fu.values); rtol=1e-4, atol=tol)
        @test maximum(
            abs.(
                Matrix(Fl.vectors) *
                LinearAlgebra.Diagonal(Fl.values) *
                Matrix(Fl.vectors)' .- H,
            ),
        ) < tol * max(1, LinearAlgebra.norm(H))
        @test isapprox(
            sort(Jabr.eigvals(M; hermitian=true, uplo=:L)),
            sort(Fl.values);
            rtol=1e-4,
            atol=tol,
        )
    end
    # Zero, diagonal and symmetric-wrapper inputs.
    for T in (Float64, ComplexF64)
        Z = zeros(T, 4, 4)
        Fz = Jabr.eigen(spec_wrap(fam, Z); hermitian=true)
        @test all(iszero, Fz.values)
        @test Matrix(Fz.vectors) ≈ spec_eye(T, 4)
        D = T[1 0 0; 0 -2 0; 0 0 3]
        Fd = Jabr.eigen(spec_wrap(fam, D); hermitian=true)
        @test Fd.values ≈ T[-2, 1, 3]
        S = T <: Complex ? LinearAlgebra.Hermitian : LinearAlgebra.Symmetric
        A = spec_data(T, 5, 5, 3.5)
        H = A + A' + T(0.5) * spec_eye(T, 5)
        Fw = Jabr.eigen(S(spec_wrap(fam, H)))
        @test maximum(
            abs.(
                Matrix(Fw.vectors) *
                LinearAlgebra.Diagonal(Fw.values) *
                Matrix(Fw.vectors)' .- H,
            ),
        ) < spec_tol(T) * max(1, LinearAlgebra.norm(H))
    end
end

@testset "General eigen ($fam)" for fam in FAMILIES
    for T in (Float64, Float32, ComplexF64, ComplexF32)
        tol = spec_tol(T)
        R = real(T)
        for n in (1, 2, 3, 5, 12)
            A = spec_data(T, n, n, 2.0)
            if n > 1
                A = A + T(2) * spec_eye(T, n)
            end
            M = spec_wrap(fam, A)
            F = Jabr.eigen(M)
            vals = F.values
            vecs = Matrix(F.vectors)
            C = T <: Complex ? T : Complex{R}
            @test eltype(F) === C
            @test size(F) == (n, n)
            @test Jabr.issuccess(F)
            @test maximum(abs.(A * vecs .- vecs * LinearAlgebra.Diagonal(vals))) <
                tol * max(1, LinearAlgebra.norm(A))
            ref = LinearAlgebra.eigen(copy(A))
            @test spec_set_matches(vals, ref.values, 5e-4)
            @test spec_set_matches(Jabr.eigvals(M), vals, 1e-6)
            if n <= 5
                Mr = Matrix(F)
                @test maximum(abs.(Mr .- A)) < tol * max(1, LinearAlgebra.norm(A))
            end
        end
        # Structured/special inputs: zero, diagonal, triangular and cyclic
        # permutation (which exercises exceptional QR shifts).
        for A in (
            zeros(T, 4, 4),
            T[i == j ? i : 0 for i in 1:4, j in 1:4],
            T[i <= j ? (i + j) / 10 : 0 for i in 1:4, j in 1:4],
            T[(i == j + 1 || (i == 1 && j == 4)) ? 1 : 0 for i in 1:4, j in 1:4],
        )
            F = Jabr.eigen(spec_wrap(fam, A))
            vals = F.values
            vecs = Matrix(F.vectors)
            tol2 = T === Float64 || T === ComplexF64 ? 1e-8 : 2e-3
            @test maximum(abs.(A * vecs .- vecs * LinearAlgebra.Diagonal(vals))) <
                tol2 * max(1, LinearAlgebra.norm(A))
            @test all(isfinite, vecs)
        end
    end
    # Explicit complex-symmetric wrapper follows the general path.
    A = spec_data(ComplexF64, 4, 4, 3.0)
    As = A + transpose(A)
    F = Jabr.eigen(LinearAlgebra.Symmetric(spec_wrap(fam, As)))
    @test maximum(
        abs.(As * Matrix(F.vectors) .- Matrix(F.vectors) * LinearAlgebra.Diagonal(F.values))
    ) < 1e-8 * max(1, LinearAlgebra.norm(As))
end

@testset "SVD ($fam)" for fam in FAMILIES
    for T in (Float64, Float32, ComplexF64, ComplexF32)
        tol = spec_tol(T)
        for (m, n) in ((1, 1), (4, 4), (5, 3), (3, 5), (10, 6), (6, 10))
            A = spec_data(T, m, n, 4.0)
            for full in (false, true)
                M = spec_wrap(fam, A)
                F = Jabr.svd(M; full=full)
                U = Matrix(F.U)
                S = F.S
                Vt = Matrix(F.Vt)
                r = min(m, n)
                @test eltype(F) === T
                @test size(F) == (m, n)
                @test Jabr.issuccess(F)
                @test length(S) == r
                @test issorted(S; rev=true)
                @test size(U, 2) == (full ? m : r)
                @test size(Vt, 1) == (full ? n : r)
                @test size(Vt, 2) == n
                sig = zeros(T, size(U, 2), size(Vt, 1))
                for i in 1:r
                    sig[i, i] = S[i]
                end
                @test maximum(abs.(U * sig * Vt .- A)) < tol * max(1, LinearAlgebra.norm(A))
                rU = full ? m : r
                rV = full ? n : r
                @test maximum(abs.(U' * U .- spec_eye(T, rU))) < tol * 100
                @test maximum(abs.(Vt * Vt' .- spec_eye(T, rV))) < tol * 100
                @test isapprox(Jabr.svdvals(M), S; rtol=2e-4, atol=tol)
                if m <= 5 && n <= 5
                    @test maximum(abs.(Matrix(F) .- A)) <
                        tol * max(1, LinearAlgebra.norm(A))
                end
            end
        end
    end
    # Rank-deficient and zero matrices, plus the V alias.
    for T in (Float64, ComplexF64)
        for (m, n) in ((4, 4), (3, 5), (5, 3))
            for A in (zeros(T, m, n), ones(T, m, n))
                F = Jabr.svd(spec_wrap(fam, A); full=true)
                U = Matrix(F.U)
                Vt = Matrix(F.Vt)
                S = F.S
                sig = zeros(T, m, n)
                for i in 1:min(m, n)
                    sig[i, i] = S[i]
                end
                @test maximum(abs.(U * sig * Vt .- A)) <
                    1e-8 * max(1, LinearAlgebra.norm(A))
                @test maximum(abs.(Matrix(F.V) .- Vt')) < 1e-12
            end
        end
    end
end

@testset "Row-major, workspaces and threads" begin
    for fam in FAMILIES
        T = Float64
        n = 8
        A = spec_data(T, n, n, 5.0)
        H = A + A' + T(0.5) * spec_eye(T, n)
        B = spec_data(T, n, n, 6.0) + T(3) * spec_eye(T, n)
        Hm = spec_wrap(fam, H; rowmajor=true)
        Bm = spec_wrap(fam, B; rowmajor=true)
        Am = spec_wrap(fam, A; rowmajor=true)
        for threads in (1, 2)
            ws = if fam === Julia
                Jabr.JuliaBlas3.Workspace(T, threads)
            else
                Zig.Workspace{T}(threads)
            end
            Fe = Jabr.eigen(Hm; hermitian=true, threads=threads, ws=ws)
            @test maximum(
                abs.(
                    Matrix(Fe.vectors) *
                    LinearAlgebra.Diagonal(Fe.values) *
                    Matrix(Fe.vectors)' .- H,
                ),
            ) < 1e-8 * max(1, LinearAlgebra.norm(H))
            Fg = Jabr.eigen(Bm; threads=threads, ws=ws)
            @test maximum(
                abs.(
                    B * Matrix(Fg.vectors) .-
                    Matrix(Fg.vectors) * LinearAlgebra.Diagonal(Fg.values),
                ),
            ) < 1e-7 * max(1, LinearAlgebra.norm(B))
            Fs = Jabr.svd(Am; threads=threads, ws=ws)
            U = Matrix(Fs.U)
            Vt = Matrix(Fs.Vt)
            sig = zeros(T, size(U, 2), size(Vt, 1))
            for i in 1:n
                sig[i, i] = Fs.S[i]
            end
            @test maximum(abs.(U * sig * Vt .- A)) < 1e-8 * max(1, LinearAlgebra.norm(A))
            fam === Zig && close(ws)
        end
    end
end

@testset "API errors ($fam)" for fam in FAMILIES
    A = spec_wrap(fam, spec_data(Float64, 3, 4, 1.0))
    @test_throws DimensionMismatch Jabr.eigen(A)
    @test_throws DimensionMismatch Jabr.eigvals(A)
    if fam === Julia
        @test_throws ArgumentError Jabr.eigen(Jabr.ColMajorMatrix(BigFloat[1 0; 0 1]))
    end
end

end # module
