# Dense factorizations: Cholesky, LDLT (unpivoted and Bunch-Kaufman), LU,
# QR (unpivoted blocked and column-pivoted), and LQ, on both matrix families.
#
# Covers accessors, reconstruction, solves, in-place variants, determinants,
# rectangular shapes, pivoting/block2, exceptions, row- and column-major
# inputs, generic scalars (BigFloat), and every Zig scalar family when
# libjabr is built.

module TestJabrFactorizations

using Test, Jabr
using Jabr: Julia, Zig

const ZIG = Zig.isavailable()
const FAMILIES = ZIG ? (Julia, Zig) : (Julia,)

function fact_data(::Type{T}, m::Int, n::Int, seed::Real=1.0) where {T}
    [T(sin(1.7 * (i + 3j) + 0.31 * i * j + seed) +
       0.7 * cos(0.43 * i * i - 0.27 * j * j + 0.11 * i * j + 2seed) +
       (T <: Complex ? im * (cos(0.9 * (i + 2j) - 1.1 * seed) +
                             0.5 * sin(0.17 * i * j + 0.3 * i - 0.5 * j)) : 0.0)) for i in 1:m, j in 1:n]
end
eye_like(::Type{T}, n::Int) where {T} = T[i == j ? one(T) : zero(T) for i in 1:n, j in 1:n]
fact_tol(::Type{T}) where {T<:BigFloat} = BigFloat(1e-40)
fact_tol(::Type{T}) where {T} = (T === Float64 || T === ComplexF64) ? 1e-10 :
                                (T === Float32 || T === ComplexF32) ? 5e-4 : 5e-3

function wrap(fam::Module, A::AbstractMatrix; rowmajor::Bool=false)
    if rowmajor
        return fam.RowMajorMatrix(vec(permutedims(A)), size(A)...)
    end
    return fam.ColMajorMatrix(colmajor(copy(A)))
end

# Families/layouts exercised for a supported float/complex type.
layouts(fam) = fam === Zig ? (false, true) : (false,)

@testset "Cholesky ($fam)" for fam in FAMILIES
    for T in (Float64, Float32, ComplexF64, ComplexF32)
        tol = fact_tol(T)
        for n in (1, 2, 5, 70)
            B = fact_data(T, n, n, 1.0)
            A = B * B' + T(n) * eye_like(T, n)
            b = fact_data(T, n, 1, 2.0)[:]
            X = fact_data(T, n, 2, 3.0)
            for rowmajor in layouts(fam)
                F = Jabr.cholesky(wrap(fam, A; rowmajor=rowmajor))
                r = tol * 100
                @test F.data isa fam.LayoutMatrix
                @test size(F) == (n, n)
                @test Jabr.issuccess(F)
                @test isapprox(Matrix(F), A; rtol=r, atol=r)
                @test isapprox(Matrix(F.L) * Matrix(F.L)', A; rtol=r, atol=r)
                @test isapprox(Matrix(F.U), Matrix(F.L)'; atol=r)
                x = F \ b
                @test x isa Vector{T}
                @test isapprox(A * x, b; rtol=r, atol=r)
                Y = F \ X
                @test size(Y) == (n, 2)
                @test isapprox(A * Y, X; rtol=r, atol=r)
                @test isapprox(Jabr.ldiv!(copy(x), F, b), x; rtol=r, atol=r)
                y = copy(b)
                @test isapprox(Jabr.ldiv!(F, y), x; rtol=r, atol=r)
                @test isapprox(Jabr.solve!(copy(b), F, b), x; rtol=r, atol=r)
                if n <= 5
                    d = one(T)
                    for i in 1:n
                        d *= F.data[i, i]
                    end
                    @test isapprox(Jabr.det(F), d * d; rtol=tol*200, atol=tol*200)
                    @test isapprox(exp(Jabr.logdet(F)), d * d; rtol=tol*500, atol=tol*500)
                end
                # in-place variant
                Aip = copy(A)
                Mip = wrap(fam, Aip; rowmajor=rowmajor)
                Fip = Jabr.cholesky!(Mip)
                @test isapprox(Matrix(Fip), A; rtol=r, atol=r)
                @test isapprox(Aip * (Fip \ b), b; rtol=r, atol=r)
            end
            # lower-triangle input with garbage in the upper triangle
            Ag = copy(A)
            for j in 1:n, i in 1:(j - 1)
                Ag[i, j] = T(1e3)
            end
            Fl = Jabr.cholesky(wrap(fam, Ag); uplo=:L)
            @test isapprox(Matrix(Fl), A; rtol=tol*100, atol=tol*100)
        end
        N = -eye_like(T, 3)
        @test_throws Jabr.PosDefException Jabr.cholesky(wrap(fam, N))
        B = fact_data(T, 4, 4, 1.5)
        A = B * B' + T(4) * eye_like(T, 4)
        Fh = Jabr.cholesky(hermitian(A))
        @test isapprox(Matrix(Fh), A; rtol=tol*100, atol=tol*100)
    end
    if fam === Julia
        T = BigFloat
        B = fact_data(T, 5, 5, 1.0)
        A = B * B' + T(5) * eye_like(T, 5)
        F = Jabr.cholesky(wrap(fam, A))
        @test maximum(abs.(Matrix(F) .- A)) < BigFloat(1e-35)
        b = ones(T, 5)
        @test maximum(abs.(A * (F \ b) .- b)) < BigFloat(1e-35)
    end
end

@testset "LU ($fam)" for fam in FAMILIES
    for T in (Float64, Float32, ComplexF64, ComplexF32)
        tol = fact_tol(T)
        for (m, n) in ((1, 1), (4, 4), (5, 5), (70, 70), (3, 5), (5, 3), (40, 20), (20, 40))
            A = fact_data(T, m, n, 2.0)
            m == n && (A += T(5) * eye_like(T, m))
            for rowmajor in layouts(fam)
                F = Jabr.lu(wrap(fam, A; rowmajor=rowmajor))
                r = tol * 150
                @test size(F) == (m, n)
                @test Jabr.issuccess(F)
                @test isapprox(Matrix(F), A; rtol=r, atol=r)
                @test isapprox(Matrix(F.L) * Matrix(F.U), A[F.p, :]; rtol=r, atol=r)
                @test length(F.ipiv) == min(m, n)
                @test sort(F.p) == collect(1:m)
                if m == n
                    b = fact_data(T, m, 1, 3.0)[:]
                    X = fact_data(T, m, 2, 4.0)
                    x = F \ b
                    @test x isa Vector{T}
                    @test isapprox(A * x, b; rtol=r*4, atol=r*4)
                    Y = F \ X
                    @test size(Y) == (m, 2)
                    @test isapprox(A * Y, X; rtol=r*4, atol=r*4)
                    @test isapprox(Jabr.ldiv!(copy(x), F, b), x; rtol=r*4, atol=r*4)
                    Aip = wrap(fam, copy(A); rowmajor=rowmajor)
                    Fip = Jabr.lu!(Aip)
                    @test isapprox(Matrix(Fip), A; rtol=r, atol=r)
                end
            end
        end
        Z = zeros(T, 3, 3)
        @test_throws Jabr.SingularException Jabr.lu(wrap(fam, Z))
        Fz = Jabr.lu(wrap(fam, Z); check=false)
        @test !Jabr.issuccess(Fz)
        @test length(Fz.ipiv) == 3
        @test all(i -> 1 <= i <= 3, Fz.ipiv)
        @test sort(Fz.p) == collect(1:3)
    end
    if fam === Julia
        T = BigFloat
        A = fact_data(T, 5, 5, 2.0) + T(5) * eye_like(T, 5)
        F = Jabr.lu(wrap(fam, A))
        @test maximum(abs.(Matrix(F) .- A)) < BigFloat(1e-35)
        b = T[1, 2, 3, 4, 5]
        @test maximum(abs.(A * (F \ b) .- b)) < BigFloat(1e-35)
    end
end

@testset "QR and LQ ($fam)" for fam in FAMILIES
    for T in (Float64, Float32, ComplexF64, ComplexF32)
        tol = fact_tol(T)
        for (m, n) in ((1, 1), (4, 4), (5, 4), (4, 5), (70, 30), (30, 70))
            A = fact_data(T, m, n, 3.0)
            m == n && (A += T(2) * eye_like(T, m))
            for pivot in (false, true), full in (false, true)
                for rowmajor in layouts(fam)
                    F = Jabr.qr(wrap(fam, A; rowmajor=rowmajor); pivot=pivot, full=full)
                    r = tol * 250
                    @test size(F) == (m, n)
                    @test length(F.tau) == min(m, n)
                    @test length(F.p) == n
                    @test isapprox(Matrix(F), A; rtol=r, atol=r)
                    Q = Matrix(F.Q)
                    R = Matrix(F.R)
                    Ap = pivot ? A[:, F.p] : A
                    @test isapprox(Q * R, Ap; rtol=r, atol=r)
                    @test isapprox(Q' * Q, eye_like(T, size(Q, 2)); rtol=r, atol=r)
                    @test full ? size(Q) == (m, m) : size(Q) == (m, min(m, n))
                    @test full ? size(R) == (m, n) : size(R) == (min(m, n), n)
                    pivot ? (@test sort(F.p) == collect(1:n)) : (@test F.p == collect(1:n))
                end
            end
            if m >= n
                A2 = m == n ? A + T(2) * eye_like(T, m) : A
                Xtrue = fact_data(T, n, 2, 7.0)
                B = A2 * Xtrue
                F = Jabr.qr(wrap(fam, A2))
                X = F \ B
                r = tol * 400
                @test size(X) == (n, 2)
                @test isapprox(A2 * X, B; rtol=r, atol=r)
                @test isapprox(X, Xtrue; rtol=r, atol=r)
                b = A2 * Xtrue[:, 1]
                @test isapprox(A2 * (F \ b), b; rtol=r, atol=r)
                Fp = Jabr.qr(wrap(fam, A2); pivot=true)
                @test isapprox(A2 * (Fp \ b), b; rtol=r, atol=r)
            end
            Aip = wrap(fam, copy(A))
            Fip = Jabr.qr!(Aip)
            @test isapprox(Matrix(Fip), A; rtol=tol*250, atol=tol*250)
            # LQ
            for rowmajor in layouts(fam)
                G = Jabr.lq(wrap(fam, A; rowmajor=rowmajor))
                r = tol * 250
                @test size(G) == (m, n)
                @test isapprox(Matrix(G), A; rtol=r, atol=r)
                @test isapprox(Matrix(G.L) * Matrix(G.Q), A; rtol=r, atol=r)
                @test size(Matrix(G.Q), 1) == min(m, n)
                @test length(G.tau) == min(m, n)
                if m <= n
                    A2 = m == n ? A + T(2) * eye_like(T, m) : A
                    G2 = Jabr.lq(wrap(fam, A2; rowmajor=rowmajor))
                    b = fact_data(T, m, 1, 5.0)[:]
                    x = G2 \ b
                    @test size(x) == (n,)
                    @test isapprox(A2 * x, b; rtol=tol*400, atol=tol*400)
                end
            end
            Gip = wrap(fam, copy(A))
            Glp = Jabr.lq!(Gip)
            @test isapprox(Matrix(Glp), A; rtol=tol*250, atol=tol*250)
        end
    end
    if fam === Julia
        T = BigFloat
        A = fact_data(T, 4, 4, 3.0) + T(2) * eye_like(T, 4)
        F = Jabr.qr(wrap(fam, A))
        @test maximum(abs.(Matrix(F) .- A)) < BigFloat(1e-35)
        b = T[1, 2, 3, 4]
        @test maximum(abs.(A * (F \ b) .- b)) < BigFloat(1e-35)
        G = Jabr.lq(wrap(fam, A))
        @test maximum(abs.(Matrix(G) .- A)) < BigFloat(1e-35)
        @test maximum(abs.(A * (G \ b) .- b)) < BigFloat(1e-35)
    end
end

@testset "LDLT ($fam)" for fam in FAMILIES
    for T in (Float64, Float32, ComplexF64, ComplexF32)
        tol = fact_tol(T)
        # 70 > 64 covers multiple Bunch-Kaufman panels (and Zig reusing D
        # as the panel workspace).
        for n in (1, 2, 4, 5, 40, 70)
            B = fact_data(T, n, n, 6.0)
            H = B + B' + T(0.5) * eye_like(T, n)
            b = fact_data(T, n, 1, 8.0)[:]
            for rowmajor in layouts(fam)
                F = Jabr.ldlt(wrap(fam, H; rowmajor=rowmajor); pivot=true)
                r = tol * 500
                @test size(F) == (n, n)
                @test Jabr.issuccess(F)
                @test sort(F.p) == collect(1:n)
                @test length(F.block2) == n
                @test isapprox(Matrix(F), H; rtol=r, atol=r)
                L = Matrix(F.L)
                D = Matrix(F.D)
                @test isapprox(L * D * L', H[F.p, F.p]; rtol=r, atol=r)
                x = F \ b
                @test isapprox(H * x, b; rtol=r, atol=r)
                Hd = H + T(4) * eye_like(T, n)
                Fu = Jabr.ldlt(wrap(fam, Hd; rowmajor=rowmajor); pivot=false)
                @test Fu.p == collect(1:n)
                @test all(!, Fu.block2)
                @test isapprox(Matrix(Fu), Hd; rtol=r, atol=r)
                @test isapprox(Hd * (Fu \ b), b; rtol=r, atol=r)
                Fb = Jabr.bunchkaufman(wrap(fam, H; rowmajor=rowmajor))
                @test Fb.p isa Vector{Int}
            end
        end
        H0 = Float64[0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 1.0]
        H = T.(H0)
        F2 = Jabr.ldlt(wrap(fam, H); pivot=true)
        @test any(F2.block2)
        @test isapprox(Matrix(F2), H; rtol=tol*500, atol=tol*500)
        b = T[1, 2, 3]
        @test isapprox(H * (F2 \ b), b; rtol=tol*500, atol=tol*500)
        if T <: Complex
            M = Complex{Float64}[4+0.1im 0.5-0.2im 0.2+0.3im;
                                 0.5-0.2im 5+0.3im -0.4+0.1im;
                                 0.2+0.3im -0.4+0.1im 6+0.2im]
            Ms = T.(M)
            bs = T[1.0 + 0.2im, 2.0 - 0.1im, 3.0 + 0.3im]
            for pivot in (true, false)
                Fs = Jabr.ldlt(symmetric(wrap(fam, Ms)); pivot=pivot)
                @test isapprox(Matrix(Fs), Ms; rtol=tol*500, atol=tol*500)
                @test isapprox(Ms * (Fs \ bs), bs; rtol=tol*500, atol=tol*500)
            end
        end
        Hip = wrap(fam, copy(H))
        Fip = Jabr.ldlt!(Hip)
        @test isapprox(Matrix(Fip), H; rtol=tol*500, atol=tol*500)
        Z = zeros(T, 2, 2)
        @test_throws Jabr.SingularException Jabr.ldlt(wrap(fam, Z); pivot=true)
        Fz = Jabr.ldlt(wrap(fam, Z); pivot=true, check=false)
        @test !Jabr.issuccess(Fz)
        # A NaN diagonal in the last column is a singular pivot (it must not
        # fall through to a 2x2 pivot past the end of the matrix).
        for n in (1, 3, 66)
            Hn = fact_data(T, n, n, 2.0); Hn = Hn + Hn' + T(2n) * eye_like(T, n)
            Hn[n, n] = T(NaN)
            @test_throws Jabr.SingularException Jabr.ldlt(wrap(fam, Hn); pivot=true)
            Fn = Jabr.ldlt(wrap(fam, Hn); pivot=true, check=false)
            @test Fn.info == n
        end
    end
    if fam === Julia
        T = BigFloat
        B = fact_data(T, 5, 5, 6.0)
        H = B + B' + T(0.5) * eye_like(T, 5)
        F = Jabr.ldlt(wrap(fam, H); pivot=true)
        @test maximum(abs.(Matrix(F) .- H)) < BigFloat(1e-35)
        b = T[1, 2, 3, 4, 5]
        @test maximum(abs.(H * (F \ b) .- b)) < BigFloat(1e-35)
        # Non-layout, non-Matrix sources (a SubArray of a Matrix) go through
        # the generic symmetric copy, which must fill the lower triangle.
        for Tv in (Float64, ComplexF64), uplo in (:U, :L)
            n = 70
            Bv = fact_data(Tv, n, n, 3.0); Hv = Bv + Bv' + Tv(0.5) * eye_like(Tv, n)
            Pad = zeros(Tv, n + 3, n + 3); Pad[1:n, 1:n] = Hv
            Fv = Jabr.ldlt(Jabr.hermitian(view(Pad, 1:n, 1:n), uplo))
            @test isapprox(Matrix(Fv), Hv; rtol=1e-9, atol=1e-9)
        end
    end
end

@testset "dense solves and helpers" begin
    # Determinants: diagonal/permutation references for each factorization.
    for fam in FAMILIES
        D = wrap(fam, Float64[2.0 0 0; 0 -3.0 0; 0 0 4.0])
        @test Jabr.cholesky(wrap(fam, Float64[4.0 0 0; 0 9.0 0; 0 0 16.0])).data isa fam.LayoutMatrix
        @test Jabr.det(Jabr.cholesky(wrap(fam, Float64[4.0 0 0; 0 9.0 0; 0 0 16.0]))) ≈ 576.0
        @test Jabr.det(Jabr.lu(D)) ≈ -24.0
        @test Jabr.det(Jabr.qr(wrap(fam, Float64[2.0 1 0; 0 3.0 1; 0 0 -4.0]))) ≈ -24.0
        @test Jabr.det(Jabr.ldlt(D)) ≈ -24.0
        @test Jabr.det(Jabr.lq(wrap(fam, Float64[2.0 1 0; 0 3.0 1; 0 0 -4.0]))) ≈ -24.0
        # Column-pivoted QR determinant includes the permutation sign.
        P = Float64[0 1 0; 1 0 0; 0 0 1]
        @test Jabr.det(Jabr.qr(wrap(fam, P); pivot=true)) ≈ -1.0
    end
    for T in (Float64, Float32, ComplexF64)
        tol = fact_tol(T)
        A = fact_data(T, 5, 5, 4.0) + T(5) * eye_like(T, 5)
        b = fact_data(T, 5, 1, 9.0)[:]
        for fam in FAMILIES
            for rowmajor in layouts(fam)
                M = wrap(fam, A; rowmajor=rowmajor)
                x = M \ b
                @test isapprox(A * x, b; rtol=tol*200, atol=tol*200)
                Mc = wrap(fam, A; rowmajor=rowmajor)
                @test isapprox(A * (Jabr.ldiv!(Mc, copy(b))), b; rtol=tol*200, atol=tol*200)
                @test Jabr.factorize(M) isa Jabr.LUFactor
                @test isapprox(Jabr.factorize(M) \ b, x; rtol=tol*200, atol=tol*200)
            end
        end
        S = fact_data(T, 5, 5, 5.0)
        H = S + S' + T(5) * eye_like(T, 5)
        @test isapprox(H * (hermitian(H) \ b), b; rtol=tol*200, atol=tol*200)
        Hs = Matrix(symmetric(H))
        @test isapprox(Hs * (symmetric(H) \ b), b; rtol=tol*200, atol=tol*200)
    end
end

end # module
