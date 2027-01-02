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
            # eigvals skips the updates outside the active window (LAPACK's
            # wantt = false), so it agrees with eigen to rounding, not bitwise.
            @test spec_set_matches(Jabr.eigvals(M), vals, max(1e-6, 50 * eps(R)))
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
    # `hermitian` is `nothing`, `true` or `false`; anything else is an error.
    S = spec_wrap(fam, [2.0 1.0; 1.0 2.0])
    @test_throws TypeError Jabr.eigen(S; hermitian=1)
    @test_throws TypeError Jabr.eigvals(S; hermitian=:U)
    # LinearAlgebra's eigen/svd on a Jabr matrix point to Jabr's own.
    for (f, name) in (
        (LinearAlgebra.eigen, "eigen"),
        (LinearAlgebra.eigvals, "eigvals"),
        (LinearAlgebra.svd, "svd"),
        (LinearAlgebra.svdvals, "svdvals"),
    )
        err = try
            f(S)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("Jabr.$name", err.msg)
    end
    err = try
        LinearAlgebra.eigen(S, S)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && !occursin("Jabr.eigen", err.msg)
end

@testset "Edge cases ($fam)" for fam in FAMILIES
    # Empty matrices.
    for T in (Float64, ComplexF64),
        (m, n) in ((0, 0), (3, 0), (0, 3)),
        full in (false, true)

        F = Jabr.svd(fam.ColMajorMatrix{T}(undef, m, n); full=full)
        @test isempty(F.S)
        @test size(F.U) == (m, full ? m : min(m, n))
        @test size(F.Vt) == (full ? n : min(m, n), n)
        @test isempty(Jabr.svdvals(fam.ColMajorMatrix{T}(undef, m, n)))
    end
    for T in (Float64, ComplexF64)
        E = fam.ColMajorMatrix{T}(undef, 0, 0)
        @test isempty(Jabr.eigen(E).values)
        @test isempty(Jabr.eigvals(E))
    end
    # Subnormal entries: scaling must not overflow (inv(scale) == Inf).
    for T in (Float64, ComplexF64)
        A = spec_wrap(fam, T[1e-310 0; 0 2e-310])
        @test spec_set_matches(Jabr.eigvals(A), [1e-310, 2e-310], 1e-12)
        @test spec_set_matches(Jabr.eigen(A).values, [1e-310, 2e-310], 1e-12)
        @test isapprox(Jabr.svdvals(A), [2e-310, 1e-310]; rtol=1e-12)
    end
    # NaN anywhere gives NaN results (never a clean zero decomposition).
    for T in (Float64, ComplexF64)
        A = spec_wrap(fam, T[NaN 0; 0 0])
        @test all(isnan, Jabr.eigvals(A; hermitian=true))
        @test all(isnan, Jabr.eigen(A; hermitian=true).values)
        @test all(isnan, Jabr.eigvals(A))
        @test all(isnan, Jabr.eigen(A).values)
        @test all(isnan, Jabr.svdvals(A))
        @test all(isnan, Jabr.svd(A).S)
        # Inf input behaves like NaN input (scaling by Inf would create NaN).
        A = spec_wrap(fam, T[Inf 0; 0 1])
        @test all(isnan, Jabr.eigvals(A; hermitian=true))
        @test all(isnan, Jabr.eigen(A; hermitian=true).values)
        @test all(isnan, Jabr.eigvals(A))
        @test all(isnan, Jabr.eigen(A).values)
        @test all(isnan, Jabr.svdvals(A))
        @test all(isnan, Jabr.svd(A).S)
    end
    # Moderately ill-conditioned input (cond = 1/6e-4) keeps U and V
    # orthogonal: the fast B'B singular-value path squares the condition
    # number, so it may only be taken where that stays accurate.
    for T in (Float16, Float32, Float64, ComplexF64)
        fam === Zig && !Zig.isavailable(T) && continue
        n = 24
        Q1 = Matrix(LinearAlgebra.qr(spec_data(ComplexF64, n, n, 1.0)).Q)
        Q2 = Matrix(LinearAlgebra.qr(spec_data(ComplexF64, n, n, 2.0)).Q)
        T <: Real && (Q1 = Matrix(LinearAlgebra.qr(real(Q1)).Q))
        T <: Real && (Q2 = Matrix(LinearAlgebra.qr(real(Q2)).Q))
        sv = [1.0; range(0.5, 0.01; length=n - 2); 6e-4]
        M = T.(Q1 * LinearAlgebra.Diagonal(sv) * Q2)
        F = Jabr.svd(spec_wrap(fam, M))
        U = ComplexF64.(Matrix(F.U))
        Vt = ComplexF64.(Matrix(F.Vt))
        R = real(T)
        tol = R === Float16 ? 2e-2 : 100 * n * eps(R)
        @test LinearAlgebra.opnorm(U' * U - LinearAlgebra.I) < tol
        @test LinearAlgebra.opnorm(Vt * Vt' - LinearAlgebra.I) < tol
        ref = LinearAlgebra.svdvals(ComplexF64.(M))
        stol = R === Float16 ? 2e-2 : 100 * n * eps(R)
        @test maximum(abs.(Float64.(Jabr.svdvals(spec_wrap(fam, M))) .- ref)) < stol
        @test maximum(abs.(Float64.(F.S) .- ref)) < stol
    end
    # Reconstruction needs an invertible eigenvector matrix.
    Vs = spec_wrap(fam, ComplexF64[1 1; 0 0])
    Fd = Jabr.EigenFactor(ComplexF64[1, 1], Vs, false, 2)
    @test_throws Jabr.SingularException Matrix(Fd)
    # A Jordan block's computed eigenvectors are parallel to working precision.
    for J in ([1.0 1; 0 1], [2.0 1; 0 2], [1.0 0.5; 0 1], [3.0 1 0; 0 3 1; 0 0 3])
        @test_throws Jabr.SingularException Matrix(Jabr.eigen(spec_wrap(fam, J)))
    end
    # Diagonalizable low-precision input still reconstructs (the singularity
    # test is a condition estimate, not a pivot threshold growing with n*eps).
    if fam === Julia || (Zig.isavailable(Float16) && Zig.isavailable(ComplexF16))
        for n in (8, 16)
            B = Float16.(spec_data(Float64, n, n, 3.0) .+ 2 .* spec_eye(Float64, n))
            Rc = Matrix(Jabr.eigen(spec_wrap(fam, B)))
            @test maximum(abs.(ComplexF64.(Rc) .- B)) <
                0.2 * LinearAlgebra.opnorm(Float64.(B))
        end
    end
    # Subnormal trailing vectors and tridiagonal maxima (inv overflows).
    if fam === Julia || Zig.isavailable(Float16)
        v = spec_data(Float64, 20, 2, 6.0)
        L = Float16.(v * v')
        F = Jabr.svd(spec_wrap(fam, L))
        @test all(isfinite, Float64.(F.S))
        @test maximum(abs.(Float64.(F.S) .- LinearAlgebra.svdvals(Float64.(L)))) <
            2e-2 * LinearAlgebra.opnorm(Float64.(L))
    end
    let D = Float32.(LinearAlgebra.Diagonal(vcat(ones(65), fill(1e-39, 65))))
        vals = Float64.(Jabr.eigen(spec_wrap(fam, Matrix(D)); hermitian=true).values)
        @test extrema(vals) == (Float64(Float32(1e-39)), 1.0)
    end
    # Divide-and-conquer secular roots whose residual reaches its rounding
    # floor before the step does (Wilkinson W+, exactly paired eigenvalues).
    let n = 65
        W = Float32.(
            LinearAlgebra.SymTridiagonal(abs.((-(n ÷ 2)):(n ÷ 2)) .* 1.0, ones(n - 1))
        )
        Wm = Matrix(W)
        @test maximum(
            abs.(
                Float64.(Jabr.svdvals(spec_wrap(fam, Wm))) .-
                LinearAlgebra.svdvals(Float64.(Wm)),
            ),
        ) < 1e-4 * n
    end
    let n = 67
        Q = Matrix(LinearAlgebra.qr(spec_data(Float64, n, n, 7.0)).Q)
        Pm = Q * LinearAlgebra.Diagonal(vcat(1.0:33, 1.0:34)) * Q'
        Pm = (Pm + Pm') / 2
        F = Jabr.eigen(spec_wrap(fam, Pm); hermitian=true)
        @test Float64.(F.values) ≈ sort(vcat(1.0:33, 1.0:34)) atol = 1e-10
        V = Matrix(F.vectors)
        @test LinearAlgebra.norm(Pm * V - V * LinearAlgebra.Diagonal(F.values)) < 1e-10 * n
    end
    # Complex Schur deflation is relative (Ahues-Tisseur), so tiny eigenvalues
    # agree with the real path.
    let A = [1 1 0; 1e-17 1e-20 0; 0 0 2]
        vr = sort(Jabr.eigvals(spec_wrap(fam, A)); by=real)
        vc = sort(Jabr.eigvals(spec_wrap(fam, ComplexF64.(A))); by=real)
        @test real(vc[1]) ≈ 1e-20 - 1e-17 rtol = 1e-6
        @test vc ≈ vr
    end
    # Graded low-precision input: Float16 Schur QR runs in Float32 (its relative
    # deflation products would underflow in Float16).
    for T in (Float16, ComplexF16)
        fam === Zig && !(Zig.isavailable(T) && Zig.isavailable(ComplexF16)) && continue
        G = LinearAlgebra.Diagonal([1, 1e-3, 1e-5]) * [1 2 3; 4 5 6; 7 8 10.0]
        ref = sort(LinearAlgebra.eigvals(G); by=real)
        vals = sort(ComplexF64.(Jabr.eigvals(spec_wrap(fam, T.(G)))); by=real)
        @test maximum(abs.(vals .- ref)) < 1e-2
    end
    # A well-conditioned eigenvector matrix reconstructs at any scale.
    for s in (1e-170, 1e170)
        Fs = Jabr.EigenFactor(
            ComplexF64[1, 2], spec_wrap(fam, ComplexF64[s 0; 0 s]), false, 2
        )
        @test ComplexF64.(Matrix(Fs)) ≈ ComplexF64[1 0; 0 2]
    end
    # Near-defective Float16 back-substitution: the column norm and the
    # division must not overflow (zero or NaN columns).
    for T in (Float16, ComplexF16)
        fam === Zig &&
            !(Zig.isavailable(T) && Zig.isavailable(Complex{Float16})) &&
            continue
        for A in (T[1 0 1.2; 0 1.005 1.2; 0 0 1.01], T[0.5 1 0; 0 0.4958 1; 0 0 0.5])
            F = Jabr.eigen(spec_wrap(fam, A))
            V = ComplexF64.(Matrix(F.vectors))
            @test all(isfinite, V)
            @test all(j -> abs(LinearAlgebra.norm(V[:, j]) - 1) < 1e-2, 1:3)
            Ad = ComplexF64.(A)
            @test all(
                j -> LinearAlgebra.norm(Ad * V[:, j] - F.values[j] * V[:, j]) < 2e-2, 1:3
            )
        end
    end
    # Float16 singular values iterate in Float32 (Float16 QR sweeps lose n*eps).
    if fam === Julia || Zig.isavailable(Float16)
        M = Float16.(spec_data(Float64, 130, 130, 5.0) ./ 4)
        ref = LinearAlgebra.svdvals(Float64.(M))
        @test maximum(abs.(Float64.(Jabr.svdvals(spec_wrap(fam, M))) .- ref)) <
            5e-3 * ref[1]
    end
    # Float32 singular values iterate in Float64.
    if fam === Julia || Zig.isavailable(Float32)
        M = Float32.(spec_data(Float64, 130, 130, 8.0))
        ref = LinearAlgebra.svdvals(Float64.(M))
        @test maximum(abs.(Float64.(Jabr.svdvals(spec_wrap(fam, M))) .- ref)) <
            1e-5 * ref[1]
    end
    # Float16 divide-and-conquer (n > 64) keeps unit eigenvectors (its merge
    # norms would overflow Float16, so it runs in Float32).
    for T in (Float16, ComplexF16)
        fam === Zig && !Zig.isavailable(T) && continue
        n = 130
        G = T.(spec_data(Float64, n, n, 4.0) ./ 4)
        H = G + G'
        F = Jabr.eigen(spec_wrap(fam, H); hermitian=true)
        V = ComplexF64.(Matrix(F.vectors))
        @test LinearAlgebra.opnorm(V' * V - LinearAlgebra.I) < 0.05
        ref = LinearAlgebra.eigvals(LinearAlgebra.Hermitian(ComplexF64.(H)))
        nh = LinearAlgebra.opnorm(ComplexF64.(H))
        @test maximum(abs.(Float64.(F.values) .- ref)) < 1e-2 * nh
        @test maximum(
            abs.(Float64.(Jabr.eigvals(spec_wrap(fam, H); hermitian=true)) .- ref)
        ) < 1e-2 * nh
    end
    # Divide-and-conquer merge whose largest secular root lies past the
    # midpoint of the last interval (a large coupling in the middle).
    for ecut in (3.0, 1.0)
        n = 200
        dv = [1.0 + 1e-3 * sin(i) for i in 1:n]
        ev = fill(1e-4, n - 1)
        ev[100] = ecut
        S = LinearAlgebra.SymTridiagonal(dv, ev)
        ref = LinearAlgebra.eigvals(S)
        H = spec_wrap(fam, Matrix(S))
        tol = 1e-12 * LinearAlgebra.opnorm(Matrix(S))
        @test maximum(abs.(Jabr.eigvals(H; hermitian=true) .- ref)) < tol
        @test maximum(abs.(Jabr.eigen(H; hermitian=true).values .- ref)) < tol
    end
    # Thread counts are validated on every path.
    @test_throws ArgumentError Jabr.eigvals(spec_wrap(fam, [1.0 2; 3 4]); threads=0)
    # A workspace of the wrong type is rejected on the general path too.
    A = spec_wrap(fam, spec_data(ComplexF64, 4, 4, 0.5))
    wrong =
        fam === Julia ? Jabr.JuliaBlas3.Workspace(Float32, 1) : Zig.Workspace{Float32}(1)
    @test_throws ArgumentError Jabr.eigvals(A; ws=wrong)
    @test_throws ArgumentError Jabr.eigen(A; ws=wrong)
    fam === Zig && close(wrong)
    right = if fam === Julia
        Jabr.JuliaBlas3.Workspace(ComplexF64, 1)
    else
        Zig.Workspace{ComplexF64}(1)
    end
    ref = LinearAlgebra.eigvals(Matrix(A))
    @test spec_set_matches(Jabr.eigvals(A; ws=right), ref, 1e-9)
    fam === Zig && close(right)
end

if ZIG
    @testset "Zig general eigen for types without a native real path" begin
        for T in (Float16,)
            (Zig.isavailable(T) && Zig.isavailable(Complex{T})) || continue
            B = T[4 1 0; 1 3 1; 0 1 2]
            ref = LinearAlgebra.eigvals(Float64.(B))
            @test spec_set_matches(
                ComplexF64.(Jabr.eigvals(Zig.ColMajorMatrix(B))), ref, 5e-3
            )
            F = Jabr.eigen(Zig.ColMajorMatrix(B))
            @test eltype(F.values) === Complex{T}
            @test spec_set_matches(ComplexF64.(F.values), ref, 5e-3)
            # The caller's workspace is checked even though it is not used.
            wrong = Zig.Workspace{Float32}(1)
            @test_throws ArgumentError Jabr.eigen(Zig.ColMajorMatrix(B); ws=wrong)
            @test_throws ArgumentError Jabr.eigvals(Zig.ColMajorMatrix(B); ws=wrong)
            close(wrong)
            right = Zig.Workspace{T}(1)
            @test spec_set_matches(
                ComplexF64.(Jabr.eigvals(Zig.ColMajorMatrix(B); ws=right)), ref, 5e-3
            )
            close(right)
        end
    end
end

@testset "Review regressions (Jabr.Julia)" begin
    # A complex pair whose 2x2 Schur block product b*c underflows stays complex.
    A = Julia.ColMajorMatrix([1.0 0 0; 0 0 1e-170; 0 -1e-170 0])
    F = Jabr.eigen(A)
    @test sort(imag.(F.values)) == [-1e-170, 0.0, 1e-170]
    @test Jabr.eigvals(A) == F.values
    @test Matrix(F) ≈ [1.0 0 0; 0 0 1e-170; 0 -1e-170 0]
    # eig and eigvals agree bit for bit and complex pairs are exact conjugates.
    B = Julia.ColMajorMatrix([0.3 -1.2 0.5; 0.9 0.1 -0.7; -0.4 0.8 0.2])
    w = Jabr.eigen(B).values
    @test w == Jabr.eigvals(B)
    c = w[imag.(w) .!= 0]
    @test c[1:2:end] == conj.(c[2:2:end])
    # Power-of-two scaling keeps huge diagonal entries exact.
    D = Julia.ColMajorMatrix(Float16[30000 0; 0 15000])
    @test Jabr.svdvals(D) == Float16[30000, 15000]
    # uplo is validated even on the general path.
    @test_throws ArgumentError Jabr.eigen(B; uplo=:X)
    @test_throws ArgumentError Jabr.eigvals(B; uplo=:X)
    # A reshaped view of a Zig vector has no Zig matrix descriptor: refused.
    zr = reshape(view(Zig.LayoutVector([1.0, 2, 3, 4]), 1:4), 2, 2)
    @test_throws ArgumentError Jabr.svd(zr)
    @test_throws ArgumentError Jabr.eigvals(zr)
end

end # module
