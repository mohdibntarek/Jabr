# Dense factorizations: Cholesky, LDLT (unpivoted and Bunch-Kaufman), LU,
# QR (unpivoted blocked and column-pivoted), and LQ, on both matrix families.
#
# Covers accessors, reconstruction, solves, in-place variants, determinants,
# rectangular shapes, pivoting/block2, exceptions, row- and column-major
# inputs, generic scalars (BigFloat), and every Zig scalar family when
# libjabr is built.

module TestJabrFactorizations

using Test, Jabr
using LinearAlgebra: LinearAlgebra
using Jabr: Julia, Zig

const ZIG =
    Zig.isavailable(Float32) &&
    Zig.isavailable(Float64) &&
    Zig.isavailable(ComplexF32) &&
    Zig.isavailable(ComplexF64)
const FAMILIES = ZIG ? (Julia, Zig) : (Julia,)

function fact_data(::Type{T}, m::Int, n::Int, seed::Real=1.0) where {T}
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
eye_like(::Type{T}, n::Int) where {T} = T[i == j ? one(T) : zero(T) for i in 1:n, j in 1:n]
fact_tol(::Type{T}) where {T<:BigFloat} = BigFloat(1e-40)
fact_tol(::Type{T}) where {T} =
    if (T === Float64 || T === ComplexF64)
        1e-10
    elseif (T === Float32 || T === ComplexF32)
        5e-4
    else
        5e-3
    end

function wrap(fam::Module, A::AbstractMatrix; rowmajor::Bool=false)
    if rowmajor
        return fam.RowMajorMatrix(vec(permutedims(A)), size(A)...)
    end
    return fam.ColMajorMatrix(colmajor(copy(A)))
end

# Right-hand sides for a factorization of family `fam`: Zig factorizations
# take only Zig arrays (converted explicitly); the Julia family takes plain
# arrays.
rhs(fam, x::AbstractVector) = fam === Zig ? Zig.LayoutVector(copy(x)) : x
rhs(fam, X::AbstractMatrix) = fam === Zig ? Zig.ColMajorMatrix(copy(X)) : X
vectype(fam, ::Type{T}) where {T} = fam === Zig ? Zig.LayoutVector{T} : Vector{T}

# Families/layouts exercised for a supported float/complex type.
layouts(fam) = fam === Zig ? (false, true) : (false,)

@testset "Cholesky ($fam)" for fam in FAMILIES
    for T in (Float64, Float32, ComplexF64, ComplexF32)
        tol = fact_tol(T)
        # 64 is one whole row-batch leaf; 70 and 150 recurse onto leaves
        # with partial SIMD vectors.
        for n in (1, 2, 5, 64, 70, 150)
            B = fact_data(T, n, n, 1.0)
            A = B * B' + T(n) * eye_like(T, n)
            b = rhs(fam, fact_data(T, n, 1, 2.0)[:])
            X = rhs(fam, fact_data(T, n, 2, 3.0))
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
                @test x isa vectype(fam, T)
                @test isapprox(A * Array(x), b; rtol=r, atol=r)
                Y = F \ X
                @test size(Y) == (n, 2)
                @test isapprox(A * Matrix(Y), X; rtol=r, atol=r)
                @test isapprox(Jabr.ldiv!(copy(x), F, b), x; rtol=r, atol=r)
                y = copy(b)
                @test isapprox(Jabr.ldiv!(F, y), x; rtol=r, atol=r)
                @test isapprox(Jabr.solve!(copy(b), F, b), x; rtol=r, atol=r)
                if n <= 5
                    d = one(T)
                    for i in 1:n
                        d *= F.data[i, i]
                    end
                    @test isapprox(Jabr.det(F), d * d; rtol=tol * 200, atol=tol * 200)
                    @test isapprox(
                        exp(Jabr.logdet(F)), d * d; rtol=tol * 500, atol=tol * 500
                    )
                end
                # in-place variant
                Aip = copy(A)
                Mip = wrap(fam, Aip; rowmajor=rowmajor)
                Fip = Jabr.cholesky!(Mip)
                @test isapprox(Matrix(Fip), A; rtol=r, atol=r)
                @test isapprox(Aip * Array(Fip \ b), b; rtol=r, atol=r)
            end
            # lower-triangle input with garbage in the upper triangle
            Ag = copy(A)
            for j in 1:n, i in 1:(j - 1)
                Ag[i, j] = T(1e3)
            end
            # A plain matrix must be Hermitian by value (it used to be read
            # silently from triangle `uplo`); a `hermitian` view selects one.
            n > 1 && @test_throws ArgumentError Jabr.cholesky(wrap(fam, Ag); uplo=:L)
            Fl = Jabr.cholesky(hermitian(wrap(fam, Ag), :L))
            @test isapprox(Matrix(Fl), A; rtol=tol * 100, atol=tol * 100)
        end
        N = -eye_like(T, 3)
        @test_throws Jabr.PosDefException Jabr.cholesky(wrap(fam, N))
        B = fact_data(T, 4, 4, 1.5)
        A = B * B' + T(4) * eye_like(T, 4)
        Fh = Jabr.cholesky(hermitian(A))
        @test isapprox(Matrix(Fh), A; rtol=tol * 100, atol=tol * 100)
    end
    # The fused symmetry check + copy compares whole 8x8 tiles with vectors:
    # a mismatch or a mirrored NaN pair inside such a tile.
    for T in (Float64, Float32, ComplexF64, ComplexF32)
        n = 40
        B = fact_data(T, n, n, 1.0)
        A = B * B' + T(n) * eye_like(T, n)
        Ab = copy(A)
        Ab[29, 3] += T <: Complex ? T(0, 1e-3) : T(1e-3)
        @test_throws ArgumentError Jabr.cholesky(wrap(fam, Ab))
        @test Matrix(Jabr.cholesky(wrap(fam, A); uplo=:L).L) ==
            Matrix(Jabr.cholesky(wrap(fam, A); uplo=:U).L)
        An = copy(A)
        An[29, 3] = An[3, 29] = T(NaN)
        @test !Jabr.issuccess(Jabr.cholesky(wrap(fam, An); check=false))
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
                    b = rhs(fam, fact_data(T, m, 1, 3.0)[:])
                    X = rhs(fam, fact_data(T, m, 2, 4.0))
                    x = F \ b
                    @test x isa vectype(fam, T)
                    @test isapprox(A * Array(x), b; rtol=r * 4, atol=r * 4)
                    Y = F \ X
                    @test size(Y) == (m, 2)
                    @test isapprox(A * Matrix(Y), X; rtol=r * 4, atol=r * 4)
                    @test isapprox(Jabr.ldiv!(copy(x), F, b), x; rtol=r * 4, atol=r * 4)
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
        # Solving with a failed factor throws instead of returning Inf/NaN.
        @test_throws Jabr.SingularException Fz \ rhs(fam, ones(T, 3))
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
                B = rhs(fam, A2 * Xtrue)
                F = Jabr.qr(wrap(fam, A2))
                X = F \ B
                r = tol * 400
                @test size(X) == (n, 2)
                @test isapprox(A2 * Matrix(X), B; rtol=r, atol=r)
                @test isapprox(X, Xtrue; rtol=r, atol=r)
                b = rhs(fam, A2 * Xtrue[:, 1])
                @test isapprox(A2 * Array(F \ b), b; rtol=r, atol=r)
                Fp = Jabr.qr(wrap(fam, A2); pivot=true)
                @test isapprox(A2 * Array(Fp \ b), b; rtol=r, atol=r)
            end
            Aip = wrap(fam, copy(A))
            Fip = Jabr.qr!(Aip)
            @test isapprox(Matrix(Fip), A; rtol=tol * 250, atol=tol * 250)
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
                    b = rhs(fam, fact_data(T, m, 1, 5.0)[:])
                    x = G2 \ b
                    @test size(x) == (n,)
                    @test isapprox(A2 * Array(x), b; rtol=tol * 400, atol=tol * 400)
                end
            end
            Gip = wrap(fam, copy(A))
            Glp = Jabr.lq!(Gip)
            @test isapprox(Matrix(Glp), A; rtol=tol * 250, atol=tol * 250)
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
            b = rhs(fam, fact_data(T, n, 1, 8.0)[:])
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
                @test isapprox(H * Array(x), b; rtol=r, atol=r)
                Hd = H + T(4) * eye_like(T, n)
                Fu = Jabr.ldlt(wrap(fam, Hd; rowmajor=rowmajor); pivot=false)
                @test Fu.p == collect(1:n)
                @test all(!, Fu.block2)
                @test isapprox(Matrix(Fu), Hd; rtol=r, atol=r)
                @test isapprox(Hd * Array(Fu \ b), b; rtol=r, atol=r)
                Fb = Jabr.bunchkaufman(wrap(fam, H; rowmajor=rowmajor))
                @test Fb.p isa Vector{Int}
            end
        end
        H0 = Float64[0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 1.0]
        H = T.(H0)
        F2 = Jabr.ldlt(wrap(fam, H); pivot=true)
        @test any(F2.block2)
        @test isapprox(Matrix(F2), H; rtol=tol * 500, atol=tol * 500)
        b = rhs(fam, T[1, 2, 3])
        @test isapprox(H * Array(F2 \ b), b; rtol=tol * 500, atol=tol * 500)
        if T <: Complex
            M = Complex{Float64}[
                4 + 0.1im 0.5 - 0.2im 0.2 + 0.3im;
                0.5 - 0.2im 5 + 0.3im -0.4 + 0.1im;
                0.2 + 0.3im -0.4 + 0.1im 6 + 0.2im
            ]
            Ms = T.(M)
            bs = rhs(fam, T[1.0 + 0.2im, 2.0 - 0.1im, 3.0 + 0.3im])
            for pivot in (true, false)
                Fs = Jabr.ldlt(symmetric(wrap(fam, Ms)); pivot=pivot)
                @test isapprox(Matrix(Fs), Ms; rtol=tol * 500, atol=tol * 500)
                @test isapprox(Ms * Array(Fs \ bs), bs; rtol=tol * 500, atol=tol * 500)
            end
        end
        Hip = wrap(fam, copy(H))
        Fip = Jabr.ldlt!(Hip)
        @test isapprox(Matrix(Fip), H; rtol=tol * 500, atol=tol * 500)
        Z = zeros(T, 2, 2)
        @test_throws Jabr.SingularException Jabr.ldlt(wrap(fam, Z); pivot=true)
        Fz = Jabr.ldlt(wrap(fam, Z); pivot=true, check=false)
        @test !Jabr.issuccess(Fz)
        @test_throws Jabr.SingularException Fz \ rhs(fam, ones(T, 2))
        # A NaN diagonal in the last column is a singular pivot (it must not
        # fall through to a 2x2 pivot past the end of the matrix).
        for n in (1, 3, 66)
            Hn = fact_data(T, n, n, 2.0)
            Hn = Hn + Hn' + T(2n) * eye_like(T, n)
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
            Bv = fact_data(Tv, n, n, 3.0)
            Hv = Bv + Bv' + Tv(0.5) * eye_like(Tv, n)
            Pad = zeros(Tv, n + 3, n + 3)
            Pad[1:n, 1:n] = Hv
            Fv = Jabr.ldlt(Jabr.hermitian(view(Pad, 1:n, 1:n), uplo))
            @test isapprox(Matrix(Fv), Hv; rtol=1e-9, atol=1e-9)
        end
    end
end

@testset "Factor storage is tight ($fam)" for fam in FAMILIES
    # Kernels run on storage padded by one cache line when a column is a
    # multiple of 1 KiB (power-of-two cache-set aliasing), but returned
    # factors are compacted in place, so `unbox` works at every size.
    for (T, n) in ((Float64, 128), (Float32, 256), (ComplexF64, 64), (ComplexF32, 128))
        @test Jabr._factor_ld_pad(T, n) > 0
        for nn in (n - 1, n)
            A = fact_data(T, nn, nn, 3.0) + T(2nn) * eye_like(T, nn)
            r = fact_tol(T) * 400
            F = Jabr.lu(wrap(fam, A))
            @test F.data.ld == nn
            @test unbox(F.data) isa Matrix{T}
            @test isapprox(Matrix(F.L) * Matrix(F.U), A[F.p, :]; rtol=r, atol=r)
            Q = Jabr.qr(wrap(fam, A); pivot=true)
            @test Q.data.ld == nn
            @test isapprox(Matrix(Q), A; rtol=r, atol=r)
            Lq = Jabr.lq(wrap(fam, A))
            @test Lq.qr.data.ld == nn
            @test unbox(Lq.qr.data) isa Matrix{T}
            @test isapprox(Matrix(Lq), A; rtol=r, atol=r)
            H = A + A'
            L = Jabr.ldlt(wrap(fam, H); pivot=true)
            @test L.Lmat.ld == nn
            @test isapprox(Matrix(L), H; rtol=r, atol=r)
            C = Jabr.cholesky(wrap(fam, H))
            @test unbox(C.data) isa Matrix{T}
            @test isapprox(Matrix(C), H; rtol=r, atol=r)
        end
    end
    # Padding is bounded: short columns are never padded.
    @test Jabr._factor_ld_pad(Float32, 1) == 0
    E = Jabr.eigen(wrap(fam, fact_data(Float64, 128, 128) |> M -> M + M'); hermitian=true)
    @test unbox(E.vectors) isa Matrix{Float64}
    S = Jabr.svd(wrap(fam, fact_data(Float64, 128, 64)))
    @test unbox(S.U) isa Matrix{Float64}
end

@testset "Factorizations accept abstract element types" begin
    # Padding only applies to fixed-size scalars; abstract element types
    # must not hit `sizeof`.
    A = Real[4 1; 1 3]
    @test Matrix(Jabr.lu(A)) ≈ A rtol = 1e-12
    @test Matrix(Jabr.qr(A)) ≈ A rtol = 1e-12
    @test Matrix(Jabr.cholesky(A)) ≈ A rtol = 1e-12
    # Pivoted LDLT used `Int` for the pivot magnitudes of `Real` (#92).
    @test Matrix(Jabr.ldlt(A; pivot=true)) ≈ A rtol = 1e-12
    @test Matrix(Jabr.ldlt(A; pivot=false)) ≈ A rtol = 1e-12
end

@testset "Review round 5 ($fam)" for fam in FAMILIES
    # Plain matrices must be Hermitian (symmetric) by value; a view or a
    # LinearAlgebra wrapper selects one triangle.
    A = [4.0 1; 2 3]
    @test_throws ArgumentError Jabr.cholesky(wrap(fam, A))
    @test_throws ArgumentError Jabr.ldlt(wrap(fam, A))
    @test_throws ArgumentError Jabr.bunchkaufman(wrap(fam, A))
    @test_throws ArgumentError Jabr.cholesky(wrap(fam, [4.0 1; 0 3]))
    @test Matrix(Jabr.cholesky(hermitian(wrap(fam, A), :L))) ≈ [4 2; 2 3]
    @test Matrix(Jabr.cholesky(LinearAlgebra.Symmetric(A))) ≈ [4 1; 1 3]
    @test Matrix(Jabr.cholesky(Jabr.upper(A))) ≈ [4 1; 1 3]
    @test Matrix(Jabr.cholesky(Jabr.lower(A))) ≈ [4 2; 2 3]
    @test Matrix(Jabr.cholesky(transpose(LinearAlgebra.UpperTriangular(A)))) ≈ [4 1; 1 3]
    @test Matrix(Jabr.ldlt(Jabr.lower(A))) ≈ [4 2; 2 3]
    # Complex: cholesky needs Hermitian; ldlt takes Hermitian or complex
    # symmetric by value (as LinearAlgebra's bunchkaufman), never reinterprets.
    Cs = ComplexF64[4 1 + im; 1 + im 3]
    Ch = ComplexF64[4 1 + im; 1 - im 3]
    @test_throws ArgumentError Jabr.cholesky(wrap(fam, Cs))
    @test_throws ArgumentError Jabr.cholesky(wrap(fam, ComplexF64[4 + im 0; 0 3]))
    Fs = Jabr.ldlt(wrap(fam, Cs))
    @test !Fs.herm && Matrix(Fs) ≈ Cs
    Fh = Jabr.ldlt(wrap(fam, Ch))
    @test Fh.herm && Matrix(Fh) ≈ Ch
    @test_throws ArgumentError Jabr.ldlt(wrap(fam, ComplexF64[4 1 + im; 2 3]))
    @test_throws ArgumentError Jabr.ldlt(Jabr.upper(Ch))
    # NaN entries are reported by the factorization, not as an asymmetry.
    @test_throws Jabr.PosDefException Jabr.cholesky(wrap(fam, [4.0 NaN; NaN 3]))
    # An infinite diagonal no longer gives a "successful" factor.
    @test_throws Jabr.PosDefException(1) Jabr.cholesky(wrap(fam, [Inf 1; 1 4.0]))
    @test Jabr.cholesky(wrap(fam, [4.0 1; 1 Inf]); check=false).info == 2
    # det/logdet of a failed Cholesky or unpivoted LDLT factor throw (their
    # pivots are of a partial factorization); a failed LU / Bunch-Kaufman
    # factor is exactly singular, with determinant 0.
    Fc = Jabr.cholesky(wrap(fam, [1.0 2; 2 1]); check=false)
    @test_throws Jabr.PosDefException(2) Jabr.det(Fc)
    @test_throws Jabr.PosDefException(2) Jabr.logdet(Fc)
    @test_throws Jabr.PosDefException(2) Jabr.logabsdet(Fc)
    Fu = Jabr.ldlt(wrap(fam, [0.0 1; 1 0]); pivot=false, check=false)
    @test Fu.info == 1
    @test_throws ArgumentError Jabr.det(Fu)
    @test_throws Jabr.SingularException Fu \ rhs(fam, [1.0, 2.0])
    @test Jabr.det(Jabr.ldlt(wrap(fam, [0.0 1; 1 0]))) ≈ -1
    @test Jabr.det(Jabr.ldlt(wrap(fam, zeros(2, 2)); check=false)) == 0
    @test Jabr.logabsdet(Jabr.lu(wrap(fam, [1.0 1; 1 1]); check=false))[1] == -Inf
    @test_throws Jabr.SingularException Jabr.lu(wrap(fam, [1.0 1; 1 1]); check=false) \
        rhs(fam, [1.0, 2.0])
end

@testset "Review round 5: element types and generic LU" begin
    # Integer matrices: a clear error instead of an InexactError from a kernel.
    for f in (Jabr.cholesky, Jabr.ldlt, Jabr.lu, Jabr.qr, Jabr.lq)
        @test_throws ArgumentError f([4 1; 1 3])
    end
    @test_throws ArgumentError Jabr.lu(Complex{Int}[4 1; 1 3])
    @test_throws ArgumentError Jabr.lu(Bool[1 0; 0 1])
    @test Matrix(Jabr.lu(Rational{Int}[2 1; 1 3])) == [2 1; 1 3]
    # `\` still solves integer systems in the division type.
    @test Jabr.colmajor([2 1; 1 3]) \ [1, 0] ≈ [0.6, -0.2]
    # Triangular integer solves promote to the division type too (#125).
    @test Jabr.lower([2 0; 1 3]) \ [1, 0] ≈ [0.5, -1 / 6]
    @test (Jabr.lower([2 0; 1 3]) \ [1, 0]) isa Vector{Float64}
    @test [1 0] / Jabr.lower([2 0; 1 3]) ≈ [0.5 0]
    @test Jabr.upper(Rational{Int}[2 1; 0 4]) \ Rational{Int}[1, 1] == [3 // 8, 1 // 4]
    # Generic LU (#101): a NaN below a zero pivot propagates (as LAPACK)
    # instead of being zeroed, and complex pivots use |re| + |im|.
    F = Jabr.lu(BigFloat[0 1 2 7; NaN 1 3 8; 0 4 5 9]; check=false)
    @test F.info == 1
    @test any(isnan, Matrix(F.data))
    Fc = Jabr.lu(Complex{BigFloat}[1.2 1; 0.8 + 0.8im 2])
    @test Fc.p == [2, 1]  # |0.8+0.8i|₁ = 1.6 > 1.2 > |0.8+0.8i| ≈ 1.13
    @test Fc.p == Jabr.lu(ComplexF64[1.2 1; 0.8 + 0.8im 2]).p
end

@testset "dense solves and helpers" begin
    # Determinants: diagonal/permutation references for each factorization.
    for fam in FAMILIES
        D = wrap(fam, Float64[2.0 0 0; 0 -3.0 0; 0 0 4.0])
        @test Jabr.cholesky(wrap(fam, Float64[4.0 0 0; 0 9.0 0; 0 0 16.0])).data isa
            fam.LayoutMatrix
        @test Jabr.det(Jabr.cholesky(wrap(fam, Float64[4.0 0 0; 0 9.0 0; 0 0 16.0]))) ≈
            576.0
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
                bf = rhs(fam, b)
                x = M \ bf
                @test isapprox(A * Array(x), b; rtol=tol * 200, atol=tol * 200)
                Mc = wrap(fam, A; rowmajor=rowmajor)
                @test isapprox(
                    A * Array(Jabr.ldiv!(Mc, copy(bf))), b; rtol=tol * 200, atol=tol * 200
                )
                @test Jabr.factorize(M) isa Jabr.LUFactor
                @test isapprox(Jabr.factorize(M) \ bf, x; rtol=tol * 200, atol=tol * 200)
                # Zig factorizations take only Zig right-hand sides.
                fam === Zig && @test_throws ArgumentError M \ b
            end
        end
        S = fact_data(T, 5, 5, 5.0)
        H = S + S' + T(5) * eye_like(T, 5)
        @test isapprox(H * (hermitian(H) \ b), b; rtol=tol * 200, atol=tol * 200)
        Hs = Matrix(symmetric(H))
        @test isapprox(Hs * (symmetric(H) \ b), b; rtol=tol * 200, atol=tol * 200)
    end
end

# Threaded Julia Cholesky of mid-size matrices runs the tiled task schedule;
# the factor must not depend on the thread count, and a failed pivot must be
# reported at its global index.
@testset "Tiled threaded Cholesky" for T in (Float64, Float32, ComplexF64, ComplexF32)
    tol = 50 * eps(real(T))
    for n in (520, 700)
        X = fact_data(T, n, n, 1.5)
        A = X * X' + T(n) * eye_like(T, n)
        ws = Jabr.JuliaBlas3.Workspace(T, 4)
        F4 = Jabr.cholesky(Jabr.ColMajorMatrix(A); threads=4, ws=ws)
        F2 = Jabr.cholesky(Jabr.ColMajorMatrix(A); threads=2, ws=ws)
        L4 = Matrix(F4.L)
        @test L4 == Matrix(F2.L)
        @test isapprox(L4 * L4', A; rtol=tol * n)
        @test all(i -> isreal(L4[i, i]) && real(L4[i, i]) > 0, 1:n)
    end
    n = 600
    X = fact_data(T, n, n, 2.5)
    A = X * X' + T(n) * eye_like(T, n)
    A[300, :] .= zero(T)
    A[:, 300] .= zero(T)
    A[300, 300] = -one(T)
    ws = Jabr.JuliaBlas3.Workspace(T, 4)
    @test Jabr.cholesky(Jabr.ColMajorMatrix(A); threads=4, ws=ws, check=false).info == 300
    @test_throws Jabr.PosDefException(300) Jabr.cholesky(
        Jabr.ColMajorMatrix(A); threads=4, ws=ws
    )
end

@testset "Review regressions ($fam)" for fam in FAMILIES
    # Cholesky reports the global failing pivot (not one relative to the
    # trailing half of a recursive panel).
    X = fact_data(Float64, 40, 40, 1.0)
    S = X * X' + 40 * eye_like(Float64, 40)
    S[35, 35] = -1e6
    @test Jabr.cholesky(wrap(fam, S); check=false).info == 35
    # Solving with a failed Cholesky factor throws (its partial factor would
    # give a finite, wrong solution).
    @test_throws Jabr.PosDefException(35) Jabr.cholesky(wrap(fam, S); check=false) \
        rhs(fam, ones(40))
    @test_throws Jabr.PosDefException(35) Jabr.cholesky(wrap(fam, S))
    # Inputs that are not layout matrices or `Matrix` (here a SubArray) use
    # the generic copy, which must fill the lower triangle.
    A = fact_data(Float64, 5, 5, 2.0)
    A = A * A' + 5 * eye_like(Float64, 5)
    C = Jabr.cholesky(view(A, 1:3, 1:3))
    @test Matrix(C.L) * Matrix(C.L)' ≈ A[1:3, 1:3]
    Ld = Jabr.ldlt(view(A, 1:4, 1:4))
    @test isapprox(Ld \ ones(4), A[1:4, 1:4] \ ones(4); rtol=1e-10)
    # Non-strided views keep the family of the viewed matrix (a Zig matrix
    # factors on Zig).
    Wv = wrap(fam, A)
    for V in (view(Wv, 1:2:5, 1:2:5), view(Wv, [1, 3, 2], [1, 3, 2]))
        @test Jabr.lu(V).data isa fam.LayoutMatrix
        @test Jabr.cholesky(V).data isa fam.LayoutMatrix
        @test Matrix(Jabr.cholesky(V)) ≈ Matrix(V)
    end
    # Complex symmetric (non-Hermitian) input has no Cholesky factor.
    Z = fact_data(ComplexF64, 4, 4, 3.0)
    Z = Z + transpose(Z) + 8 * eye_like(ComplexF64, 4)
    @test_throws ArgumentError Jabr.cholesky(Jabr.symmetric(wrap(fam, Z)))
    # conj(symmetric) / conj(hermitian) solves see the conjugated matrix.
    b = rhs(fam, fact_data(ComplexF64, 4, 1, 6.0)[:])
    x = Jabr.conjview(Jabr.symmetric(wrap(fam, Z))) \ b
    @test conj(Z) * Vector(x) ≈ b
    H = fact_data(ComplexF64, 4, 4, 7.0)
    H = H + H' + 8 * eye_like(ComplexF64, 4)
    x = Jabr.conjview(Jabr.hermitian(wrap(fam, H))) \ b
    @test conj(H) * Vector(x) ≈ b
    # logdet/logabsdet do not overflow when det does.
    E = 1000 * eye_like(Float64, 400)
    @test Jabr.logdet(Jabr.cholesky(wrap(fam, E))) ≈ 400 * log(1000)
    la, sg = Jabr.logabsdet(Jabr.lu(wrap(fam, -E)))
    @test la ≈ 400 * log(1000) && sg == 1
    la, sg = Jabr.logabsdet(Jabr.ldlt(wrap(fam, -E[1:301, 1:301])))
    @test la ≈ 301 * log(1000) && sg == -1
    # A complex symmetric view promoted by the RHS eltype stays symmetric
    # (not read as Hermitian). Zig arrays do not mix element types.
    if fam === Julia
        Zs = ComplexF32.(Z)
        bp = ComplexF64.(b)
        Vs = Jabr.symmetric(wrap(fam, Zs))
        @test ComplexF64.(Zs) * Vector(Vs \ bp) ≈ bp
        @test ComplexF64.(Zs) * Jabr.ldiv!(Vs, copy(bp)) ≈ bp
    end
    # Cholesky logdet is real for Hermitian input.
    @test Jabr.logdet(Jabr.cholesky(wrap(fam, H))) isa Float64
    # In-place solves: a wide LQ solution cannot fit in B; a tall QR
    # least-squares solution fills B's leading rows.
    @test_throws DimensionMismatch Jabr.ldiv!(
        Jabr.lq(wrap(fam, fact_data(Float64, 2, 4))), rhs(fam, ones(2))
    )
    Tq = fact_data(Float64, 5, 3, 8.0)
    xq = Jabr.ldiv!(Jabr.qr(wrap(fam, Tq)), rhs(fam, ones(5)))
    @test xq[1:3] ≈ Jabr.qr(wrap(fam, Tq)) \ rhs(fam, ones(5))
    # An unknown `pivot` is an error, not a silent unpivoted QR.
    @test_throws ArgumentError Jabr.qr(wrap(fam, Tq); pivot=:colum)
    @test_throws ArgumentError Jabr.qr(wrap(fam, Tq); pivot=Val(true))
    # An exactly zero QR/LQ pivot is singular (no silent Inf/NaN solution).
    Tz = copy(Tq)
    Tz[:, 2] .= 0
    @test_throws Jabr.SingularException Jabr.qr(wrap(fam, Tz)) \ rhs(fam, ones(5))
    @test_throws Jabr.SingularException Jabr.lq(wrap(fam, copy(Tz'))) \ rhs(fam, ones(3))
    # Rank-deficient pivoted QR gives the minimum-norm least-squares solution
    # (as LinearAlgebra's QRPivoted), also for an all-zero matrix.
    Td = copy(Tq)
    Td[:, 3] = Td[:, 1] + 2 * Td[:, 2]
    bd = fact_data(Float64, 5, 1, 9.0)[:]
    xd = Vector(Jabr.qr(wrap(fam, Td); pivot=true) \ rhs(fam, bd))
    @test xd ≈ LinearAlgebra.pinv(Td) * bd
    @test iszero(Vector(Jabr.qr(wrap(fam, zeros(5, 3)); pivot=true) \ rhs(fam, bd)))
    # The thin Q of a tall (and L/Q of a wide) matrix has min(m, n) columns
    # (rows) and is formed without an m x m intermediate.
    Fq = Jabr.qr(wrap(fam, fact_data(Float64, 40, 2, 3.0)))
    @test size(Fq.Q) == (40, 2) && Matrix(Fq.Q)' * Matrix(Fq.Q) ≈ eye_like(Float64, 2)
    Gq = Jabr.lq(wrap(fam, fact_data(Float64, 2, 40, 3.0)))
    @test size(Gq.Q) == (2, 40) && Matrix(Gq.Q) * Matrix(Gq.Q)' ≈ eye_like(Float64, 2)
    # Pivoted QR keeps unsquared column norms, so huge/tiny columns still
    # pivot correctly; LU/QR scaling survives subnormal pivots/columns.
    for (T, sc) in
        ((Float64, 1e160), (Float64, 1e-165), (Float32, 1.0f-23), (Float32, 1.0f20))
        Fp = Jabr.qr(wrap(fam, T[sc 0; 0 2sc]); pivot=true)
        @test Fp.p == [2, 1]
        @test abs(Fp.R[1, 1]) ≈ 2sc && abs(Fp.R[2, 2]) ≈ sc
    end
    @test Jabr.lu(wrap(fam, reshape([1e-309, 5e-310], 2, 1))).L[2, 1] ≈ 0.5
    Rs = Jabr.qr(wrap(fam, reshape([1e-310, 0.0], 2, 1))).R[1, 1]
    @test isfinite(Rs) && abs(Rs) ≈ 1e-310
    # A NaN diagonal is a singular Bunch-Kaufman / Cholesky pivot (it used
    # to fall through to a 2x2 pivot past the last column).
    for n in (1, 2, 3, 70)
        An = eye_like(Float64, n)
        An[n, n] = NaN
        @test Jabr.ldlt(wrap(fam, An); check=false).info != 0
    end
    An = 4 * eye_like(Float64, 3)
    An[2, 2] = NaN
    @test Jabr.cholesky(wrap(fam, An); check=false).info == 2
    # Non-blocked Bunch-Kaufman types flag NaN pivots too; subnormal 1x1
    # pivots divide instead of overflowing 1/d (pivoted, blocked and
    # unpivoted paths).
    An16 = Float16[NaN 1; 1 1]
    @test Jabr.ldlt(wrap(fam, An16); check=false).info == 1
    @test Jabr.ldlt(wrap(fam, An16); pivot=false, check=false).info == 1
    # Complex NaN pivots (complex absVal can hide a NaN) on every LDLT path.
    for Tc in (ComplexF16, ComplexF32, ComplexF64), piv in (true, false)
        Ac = Tc[NaN 1; 1 1]
        @test Jabr.ldlt(Jabr.hermitian(wrap(fam, Ac)); pivot=piv, check=false).info == 1
        @test_throws Jabr.SingularException Jabr.ldlt(
            Jabr.hermitian(wrap(fam, Ac)); pivot=piv
        )
    end
    # Blocked Bunch-Kaufman 2x2 pivot with a subnormal off-diagonal d21
    # (1/d21 overflowed to Inf, giving NaN in L).
    for (Tb, sb) in ((Float64, 1e-310), (Float32, 1.0f-39))
        Ab = Tb[0 1 1; 1 0 0; 1 0 1] .* sb
        Fb = Jabr.ldlt(wrap(fam, Ab))
        @test Fb.block2[1]
        @test all(isfinite, Matrix(Fb.L))
        @test Matrix(Fb.L)[3, 1:2] ≈ [0, 1] atol = 1e-6
    end
    # Zero diagonal with a tiny off-diagonal: the 1x1 pivot test underflows
    # to 0 >= 0; it must take a 2x2 pivot, not a silent zero 1x1 pivot.
    for Tz in (Float64, Float16), az in (1e-170, 1e-3)
        Tz === Float16 && az < 1e-4 && continue
        Az = Tz[0 az 0; az 0 1; 0 1 1]
        Fz = Jabr.ldlt(wrap(fam, Az); check=false)
        @test Fz.info == 0
        Mz = Float64.(Matrix(Fz))
        @test Mz ≈ Float64.(Az) rtol = 1e-2
        @test Mz[1, 2] ≈ Float64(Tz(az)) rtol = 1e-2  # the tiny entry survives
    end
    # A NaN inside a 2x2 Bunch-Kaufman block is flagged (both families).
    for Tn in (Float64, ComplexF64, Float16)
        An2 = Tn[0 1 0; 1 NaN 0; 0 0 3]
        @test Jabr.ldlt(wrap(fam, An2); check=false).info != 0
        @test_throws Jabr.SingularException Jabr.ldlt(wrap(fam, An2))
    end
    # QR keeps a NaN diagonal in R (it used to become 0 with tau = 0).
    for Tq in (Float64, ComplexF64), piv in (false, true)
        Rq = Matrix(Jabr.qr(wrap(fam, Tq[NaN 1; 0 1]); pivot=piv).R)
        @test any(isnan, Rq)
    end
    # A complex entry with one NaN component still contributes its other
    # component to the fast-path reflector scale, so the NaN propagates
    # through the reflector; for these inputs the generic `Complex{BigFloat}`
    # path gives the same NaN pattern.
    for piv in (false, true), z in (complex(NaN, 1), complex(1, NaN))
        Aq = ComplexF64[z 1; 0 1]
        Fq = Jabr.qr(wrap(fam, Aq); pivot=piv)
        @test any(isnan, Matrix(Fq.R))
        if fam === Julia
            Fb = Jabr.qr(wrap(fam, Complex{BigFloat}.(Aq)); pivot=piv)
            @test isnan.(Matrix(Fb.R)) == isnan.(Matrix(Fq.R))
        end
    end
    # As in LAPACK xLARFG, an Inf in a column propagates as NaN through its
    # reflector (on or below the diagonal, with or without a NaN).
    for Tq in (Float64, ComplexF64), piv in (false, true)
        for Ai in (Tq[2 1; Inf 1], Tq[Inf 1; 2 1], reshape(Tq[1, Inf, NaN], 3, 1))
            @test isnan(Matrix(Jabr.qr(wrap(fam, Ai); pivot=piv).R)[1, 1])
        end
        # The pivot norm of an Inf+NaN column is NaN, not Inf: it does not
        # displace a finite first column...
        Ap = Tq[1 1; 1 Inf; 1 NaN]
        piv && @test Jabr.qr(wrap(fam, Ap); pivot=true).p[1] == 1
        # ...nor keep the pivot when it is already in the first slot.
        piv && @test Jabr.qr(wrap(fam, Ap[:, [2, 1]]); pivot=true).p[1] == 2
        # A column of zeros and NaNs is not mistaken for a zero column: it
        # puts NaN on the diagonal, or (pivoted) yields to the finite column.
        Fz = Jabr.qr(wrap(fam, Tq[0 1; NaN 1]); pivot=piv)
        if piv
            @test Fz.p[1] == 2 && any(isnan, Matrix(Fz.R))
        else
            @test isnan(Matrix(Fz.R)[1, 1])
        end
    end
    if fam === Julia
        # The generic (BigFloat) pivoted path uses the same NaN pivot seed.
        Ab = BigFloat[1 1; Inf 1; NaN 1]
        @test Jabr.qr(wrap(fam, Ab); pivot=true).p[1] == 2
    end
    # Integer matrices (Julia family only; Zig matrices are float-only)
    # solve in floating point (no InexactError).
    if fam === Julia
        @test wrap(fam, [3 1; 1 2]) \ [1, 4] ≈ [-0.4, 2.2]
        @test Jabr.symmetric(wrap(fam, [3 1; 1 2])) \ [1, 4] ≈ [-0.4, 2.2]
    end
    # An Inf column has an Inf (not NaN) norm, so pivoted QR picks it first.
    Ai = fact_data(Float64, 3, 3, 1.0)
    Ai[1, 2] = Inf
    @test Jabr.qr(wrap(fam, Ai); pivot=true).p[1] == 2
    # Hermitian LDLT determinants with 2x2 blocks are exactly real.
    Hd = ComplexF64[0 2 + 1im 0; 2 - 1im 0 1; 0 1 3]
    dsg = Jabr.logabsdet(Jabr.ldlt(Jabr.hermitian(wrap(fam, Hd))))[2]
    @test imag(dsg) == 0 && real(dsg) == -1
    # Generic (Float16) LU divides by a subnormal pivot instead of inv().
    Fl = Jabr.lu(wrap(fam, Float16[1e-6 1; 5e-7 1]))
    @test all(isfinite, Matrix(Fl.L)) && all(isfinite, Matrix(Fl.U))
    @test Float64.(Matrix(Fl.L)) * Float64.(Matrix(Fl.U)) ≈
        Float64.(Float16[1e-6 1; 5e-7 1])[Fl.p, :] rtol = 1e-2
    # logabsdet of 2x2 Bunch-Kaufman blocks does not square b.
    for bb in (1e200, 1e-200)
        la, sg = Jabr.logabsdet(Jabr.ldlt(wrap(fam, [0.0 bb 0; bb 0 0; 0 0 1.0])))
        @test la ≈ 2 * log(bb) && sg == -1
    end
    # 2x2 Bunch-Kaufman pivots use the scaled formula: in Float16 the
    # naive det = a*c - |b|^2 under/overflows for |b| < 0.004 or > 256.
    for sc in (1.0, 1e5)  # off-diagonals ~0.003 and ~300; all finite in Float16
        A2 = Float16.([0 0.003 0.001; 0.003 0 0.001; 0.001 0.001 0.5] .* sc)
        F2 = Jabr.ldlt(wrap(fam, A2))
        @test F2.block2[1]
        @test all(isfinite, Matrix(F2.L))
        @test isapprox(Float64.(Matrix(F2)), Float64.(A2); rtol=5e-3)
        x2 = F2 \ rhs(fam, Float16[1, 2, 3])
        @test isapprox(Float64.(A2) * Float64.(Array(x2)), [1, 2, 3]; rtol=2e-2)
    end
    for n in (2, 70), piv in (true, false)
        As = eye_like(Float64, n)
        As[1, 1] = 1e-309
        As[2, 1] = As[1, 2] = 5e-310
        Fs = Jabr.ldlt(wrap(fam, As); pivot=piv)
        @test all(isfinite, Matrix(Fs.L)) && all(isfinite, Matrix(Fs.D))
        @test Matrix(Fs.L)[2, 1] ≈ 0.5
    end
end

# Exporting these would make them ambiguous under `using LinearAlgebra, Jabr`.
@test !(:PosDefException in names(Jabr))
@test !(:SingularException in names(Jabr))

# LinearAlgebra Symmetric/Hermitian wrappers (and packed symmetric
# matrices) keep their symmetry kind: a complex Symmetric is not read as
# Hermitian.  Solves go through Jabr.ldiv!/Jabr.ldlt (plain `\` on an
# LA.Symmetric dispatches to LinearAlgebra itself).
@testset "Symmetric wrappers keep their kind ($fam)" for fam in FAMILIES
    Z = fact_data(ComplexF64, 6, 6, 2.5) + 6 * eye_like(ComplexF64, 6)
    Zs = Z + transpose(Z)
    b = rhs(fam, fact_data(ComplexF64, 6, 1, 3.5)[:])
    for ul in (:U, :L)
        S = LinearAlgebra.Symmetric(wrap(fam, Z), ul)
        Sm = Matrix(S)
        @test !Jabr.ldlt(S).herm
        @test Matrix(Jabr.ldlt(S)) ≈ Sm
        @test Sm * Array(Jabr.ldiv!(S, copy(b))) ≈ b
        @test Matrix(Jabr.ldlt(S')) ≈ Sm'
        @test Sm' * Array(Jabr.ldiv!(S', copy(b))) ≈ b
        @test_throws ArgumentError Jabr.cholesky(S)
        H = LinearAlgebra.Hermitian(wrap(fam, Z + Z'), ul)
        Hm = Matrix(H)
        @test Hm * Array(Jabr.ldiv!(H, copy(b))) ≈ b
        @test transpose(Hm) * Array(Jabr.ldiv!(transpose(H), copy(b))) ≈ b
        @test Matrix(Jabr.ldlt(transpose(H))) ≈ transpose(Hm)
        @test Jabr.cholesky(H).info == 0
        # Packed symmetric / Hermitian.
        PS = (fam === Zig ? Jabr.ZigPackedSymmetric : Jabr.PackedSymmetric)(Zs; uplo=ul)
        @test !Jabr.ldlt(PS).herm
        @test Matrix(Jabr.ldlt(PS)) ≈ Zs
        @test_throws ArgumentError Jabr.cholesky(PS)
        PH = (fam === Zig ? Jabr.ZigPackedHermitian : Jabr.PackedHermitian)(Hm; uplo=ul)
        @test Jabr.ldlt(PH).herm
        @test Matrix(Jabr.ldlt(PH)) ≈ Hm
    end
end

# A minimal custom `Real` without `float`/`decompose` (so Base's `isinf`
# fallback throws) still factorizes through the generic QR path.
struct MyR <: Real
    v::Float64
end
for op in (:+, :-, :*, :/)
    @eval Base.$op(a::MyR, b::MyR) = MyR($op(a.v, b.v))
end
Base.:-(a::MyR) = MyR(-a.v)
Base.abs(a::MyR) = MyR(abs(a.v))
Base.sqrt(a::MyR) = MyR(sqrt(a.v))
Base.:<(a::MyR, b::MyR) = a.v < b.v
Base.:<=(a::MyR, b::MyR) = a.v <= b.v
Base.:(==)(a::MyR, b::MyR) = a.v == b.v
Base.zero(::Type{MyR}) = MyR(0.0)
Base.one(::Type{MyR}) = MyR(1.0)
Base.convert(::Type{MyR}, x::Real) = MyR(Float64(x))
Base.convert(::Type{MyR}, x::MyR) = x
MyR(x::MyR) = x
Base.promote_rule(::Type{MyR}, ::Type{<:Real}) = MyR

@testset "QR on a custom Real without isinf" begin
    A = MyR.([4.0 1 2; 1 3 0; 2 0 5])
    @test abs(Matrix(Jabr.qr(Julia.ColMajorMatrix(A)).R)[1, 1].v) ≈ sqrt(21)
    @test abs(Matrix(Jabr.qr(Julia.ColMajorMatrix(A); pivot=true).R)[1, 1].v) ≈ sqrt(29)
end

@testset "LU propagates a NaN below a zero pivot like LAPACK getf2 (#101)" begin
    for T in (Float64, Float32),
        A in (T[0 1 2 7; NaN 1 3 8; 0 4 5 9], T[0 1 2; NaN 1 3; 0 4 5])

        F = Jabr.lu(A; check=false)
        G = LinearAlgebra.lu(A; check=false)
        @test F.info == G.info == 1
        @test any(isnan, F.U) && any(isnan, G.U)
    end
    S = [1.0 2 3; 2 4 6; 1 0 1]
    @test isapprox(Jabr.lu(S; check=false).U, LinearAlgebra.lu(S; check=false).U; nans=true)
end

end # module
