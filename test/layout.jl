# Layout matrix types of both families (`Jabr.Julia.*`, `Jabr.Zig.*`):
# construction, zero-copy conversions and views, element-type support
# (including the Zig-mirroring `Float80`/`Float128`), and products on every
# scalar type the Zig library supports. Zig parts are skipped when libjabr is
# not built.

module TestJabrLayout

using Test, Jabr
using Jabr: Julia, Zig

# The Zig family tests build Float32/Float64 matrices unconditionally.
const ZIG = Zig.isavailable(Float32) && Zig.isavailable(Float64)
const FAMILIES = ZIG ? (Julia, Zig) : (Julia,)

# Reference product without LinearAlgebra (BigFloat accumulation).
function refmul(A, B)
    W = eltype(A) <: Complex || eltype(B) <: Complex ? Complex{BigFloat} : BigFloat
    m, k = size(A)
    n = size(B, 2)
    return [sum(W(A[i, q]) * W(B[q, j]) for q in 1:k) for i in 1:m, j in 1:n]
end
function relerr(X, R)
    return Float64(
        maximum(abs.(map(x -> Complex{BigFloat}(x), X) .- R)) / max(1, maximum(abs.(R)))
    )
end

@testset "construction and storage ($fam)" for fam in FAMILIES
    A = [1.0 2.0 3.0; 4.0 5.0 6.0]
    C = fam.ColMajorMatrix(A)
    R = fam.RowMajorMatrix(A)
    @test C == A && R == A
    @test layout(C) === ColMajor() && layout(R) === RowMajor()
    @test size(C) == (2, 3) && size(R) == (2, 3)
    # Wrapping a Matrix of the matching layout shares its memory.
    @test pointer(unbox(C)) == pointer(A)
    C[1, 1] = 10
    @test A[1, 1] == 10
    A[1, 1] = 1
    # Flat buffers with a padded leading dimension (no copy).
    buf = collect(1.0:12.0)
    Rp = fam.RowMajorMatrix(buf, 2, 3; ld=4)
    @test Rp == [1 2 3; 5 6 7]
    Cp = fam.ColMajorMatrix(buf, 3, 2; ld=5)
    @test Cp == [1 6; 2 7; 3 8]
    @test_throws DimensionMismatch fam.RowMajorMatrix(buf, 4, 4)
    @test_throws DimensionMismatch fam.RowMajorMatrix(buf, 2, 3; ld=2)
    # The span must fit in the vector itself, not just in its backing
    # Memory (#123): a short view would read/write past its end.
    @test_throws DimensionMismatch fam.ColMajorMatrix(view(buf, 1:4), 3, 2)
    @test_throws DimensionMismatch fam.RowMajorMatrix(view(buf, 3:6), 2, 3)
    @test_throws DimensionMismatch fam.ColMajorMatrix(view(buf, 1:6), 3, 2; ld=4)
    @test fam.ColMajorMatrix(view(buf, 2:7), 3, 2) == [2 5; 3 6; 4 7]
    # Uninitialized and similar.
    U = fam.RowMajorMatrix{Float32}(undef, 3, 2)
    @test size(U) == (3, 2) && eltype(U) == Float32 && layout(U) === RowMajor()
    if fam === Zig && !Zig.isavailable(Float16)
        # A matrix of a missing type wrapped before the library loaded:
        # `similar` makes another like it instead of throwing.
        H = Zig.ColMajorMatrix{Float16}(
            Jabr._SkipEltypeCheck(), Memory{Float16}(undef, 4), 0, 2, 2, 2
        )
        @test similar(H) isa Zig.ColMajorMatrix{Float16}
        @test transpose(H) isa Zig.RowMajorMatrix{Float16}
        @test view(H, 1:1, 1:2) isa Zig.ColMajorMatrix{Float16}
    end
    if fam === Zig && !Zig.isavailable(ComplexF64)
        # Not compiled: Zig matrices never fall back to Julia storage.
        @test_throws ArgumentError similar(C, ComplexF64, (4, 5))
    else
        S = similar(C, ComplexF64, (4, 5))
        @test S isa fam.ColMajorMatrix{ComplexF64} && size(S) == (4, 5)
    end
    # transpose is the same buffer in the other layout.
    Rt = transpose(R)
    @test Rt isa fam.ColMajorMatrix{Float64} && Rt == permutedims(A)
    @test storage(Rt) === storage(R)
    # Sub-matrix views keep the leading dimension.
    V = view(R, 1:2, 2:3)
    @test V == A[:, 2:3]
    @test V isa fam.RowMajorMatrix
    V[2, 2] = -1
    @test R[2, 3] == -1
    # copy is deep, Matrix materializes.
    @test copy(C) == C && storage(copy(C)) !== storage(C)
    @test Matrix(R) isa Matrix{Float64}
end

if ZIG
    @testset "zero-copy family conversion" begin
        A = rand(4, 3)
        J = Julia.ColMajorMatrix(A)
        Z = Zig.ColMajorMatrix(J)
        @test Z isa Zig.ColMajorMatrix{Float64}
        @test storage(Z) === storage(J) && pointer(unbox(Z)) == pointer(A)
        J2 = Julia.ColMajorMatrix(Z)
        @test storage(J2) === storage(J)
        Zr = Zig.RowMajorMatrix(transpose(A))
        @test Zr == transpose(A)
        @test ZigRowMajorMatrix === Zig.RowMajorMatrix &&
            ZigColMajorMatrix === Zig.ColMajorMatrix
        @test RowMajorMatrix === Julia.RowMajorMatrix &&
            ColMajorMatrix === Julia.ColMajorMatrix
        # Zig matrices combine only with Zig matrices: convert explicitly.
        @test_throws ArgumentError Z * transpose(J)
        @test_throws ArgumentError J * transpose(Z)
        @test (Z * transpose(Zig.ColMajorMatrix(J))) isa Zig.LayoutMatrix
        @test (J * transpose(Julia.ColMajorMatrix(Z))) isa Julia.LayoutMatrix
        @test (Z * transpose(Zig.ColMajorMatrix(J))) ≈
            (J * transpose(Julia.ColMajorMatrix(Z)))
    end

    @testset "element types" begin
        @test_throws ArgumentError Zig.ColMajorMatrix(rand(Int, 2, 2))
        @test_throws ArgumentError Zig.RowMajorMatrix{BigFloat}(undef, 2, 2)
        @test_throws ArgumentError Zig.ColMajorMatrix(Rational{Int}[1 2; 3 4])
        # Julia family: any element type.
        Q = Julia.ColMajorMatrix(Rational{Int}[1 2; 3 4])
        @test Q * Q == Rational{Int}[7 10; 15 22]
        B = Julia.RowMajorMatrix(BigFloat[1 2; 3 4])
        @test B * B == BigFloat[7 10; 15 22]
    end

    @testset "Float80 / Float128" begin
        for F in (Float80, Float128)
            Zig.isavailable(F) || continue
            @test sizeof(F) == 16
            x = F(1) / F(3)
            @test x * F(3) == F(1) || abs(Float64(x * F(3) - F(1))) < 1e-18
            @test F(2.5) + F(0.5) == F(3)
            @test F(7) - F(2) == F(5)
            @test sqrt(F(4)) == F(2)
            @test F(-1.5) < F(1) && !(F(1) < F(1)) && F(1) <= F(1)
            @test Float64(F(0.1)) == 0.1
            @test F(3) % F(2) == F(1)
            @test floor(F(2.7)) == F(2) && ceil(F(2.2)) == F(3) && trunc(F(-2.7)) == F(-2)
            @test round(F(2.5)) == F(2) || round(F(2.5)) == F(3)
            @test Int(F(42)) == 42
            @test parse(F, "1.5") == F(1.5)
            @test F(string(x)) == x || parse(F, string(x)) == x
            # Shortest strings round-trip exactly (Zig's own f80 parser does
            # not, so libjabr rounds via f128; see native/src/f80.zig).
            @test all(1:300) do i
                e = (i % 61) - 30
                y = F(Int64(i)^5 - 7 * i) / F(1000003 + 13i)
                y = e >= 0 ? y * F(10)^e : y / F(10)^(-e)
                parse(F, string(y)) == y
            end
            @test abs(F(-2)) == F(2) && -F(2) == F(-2)
            @test eps(F) < eps(Float64)
            @test isnan(F(NaN)) && isinf(F(Inf)) && !isfinite(F(-Inf))
            @test zero(F) == F(0) && one(F) == F(1)
            # Higher precision than Float64 is actually retained.
            @test Float64(F(1) / F(3)) == 1 / 3
            @test BigFloat(F(1) / F(3)) != BigFloat(1 / 3)
            # Complex arithmetic and matrix products on the Zig kernels.
            z = Complex{F}(F(1), F(2))
            @test z * conj(z) == Complex{F}(F(5), F(0))
            A = [F(i + 2j) / F(7) for i in 1:5, j in 1:4]
            B = [F(i - j) / F(3) for i in 1:4, j in 1:3]
            C = Zig.ColMajorMatrix(A) * Zig.RowMajorMatrix(B)
            @test eltype(C) == F
            @test relerr(C, refmul(A, B)) < 100 * Float64(eps(F))
        end
    end

    @testset "Zig products for every compiled scalar type" begin
        for T in (
            Float16,
            Float32,
            Float64,
            Float80,
            Float128,
            ComplexF16,
            ComplexF32,
            ComplexF64,
            Complex{Float80},
            Complex{Float128},
        )
            Zig.isavailable(T) || continue
            R = real(T)
            mk(i, j) = T <: Complex ? T(R(i) / R(7), R(j) / R(5)) : T(R(i + 2j) / R(7))
            A = [mk(i, j) for i in 1:6, j in 1:5]
            B = [mk(j, i) for i in 1:5, j in 1:4]
            tol = T <: Union{Float16,ComplexF16} ? 1e-2 : 100 * Float64(eps(R))
            for LA in (Zig.ColMajorMatrix, Zig.RowMajorMatrix),
                LB in (Zig.ColMajorMatrix, Zig.RowMajorMatrix)

                ZA = LA(A)
                ZB = LB(B)
                Rf = refmul(A, B)
                @test relerr(ZA * ZB, Rf) < tol
                @test relerr(transpose(ZB) * transpose(ZA), permutedims(Rf)) < tol
                C = LA(zeros(T, 6, 4))
                Jabr.mul!(C, ZA, ZB, T(2), T(0))
                @test relerr(C, 2 .* Rf) < tol
            end
            # Triangular solve and symmetric product.
            n = 5
            M = [i == j ? T(n + 1) : (i > j ? mk(i, j) : zero(T)) for i in 1:n, j in 1:n]
            X = Zig.ColMajorMatrix([mk(i, j) for i in 1:n, j in 1:2])
            Y = lower(Zig.RowMajorMatrix(M)) \ X
            @test relerr(
                Zig.ColMajorMatrix(M) * Y,
                refmul(Matrix(X), [one(T) zero(T); zero(T) one(T)]),
            ) < 10 * tol
            Sm = symmetric(Zig.ColMajorMatrix(M), :L)
            @test relerr(Sm * X, refmul(Matrix(Sm), Matrix(X))) < tol
        end
    end
end

@testset "gemmt!" begin
    for fam in FAMILIES, T in (Float64, ComplexF64), uplo in (:U, :L)
        fam === Zig && !Zig.isavailable(T) && continue
        A = fam.ColMajorMatrix(rand(T, 5, 3))
        B = fam.RowMajorMatrix(rand(T, 3, 5))
        C0 = rand(T, 5, 5)
        C = fam.RowMajorMatrix(copy(C0))
        gemmt!(C, A, B, T(2), T(1); uplo=uplo)
        full = 2 .* (Matrix(A) * Matrix(B)) .+ C0
        for i in 1:5, j in 1:5
            inside = uplo === :U ? i <= j : i >= j
            @test C[i, j] ≈ (inside ? full[i, j] : C0[i, j])
        end
    end
end

@testset "gemmt! generic path: alpha == 0 does not read A/B" begin
    # Non-strided operands take the generic loop (#149).
    A = view(fill(NaN, 2, 2), [1, 2], :)
    B = view(fill(Inf, 2, 2), [1, 2], :)
    for uplo in (:U, :L)
        C = fill(1.0, 2, 2)
        gemmt!(C, A, B, 0.0, 1.0; uplo=uplo)
        @test C == fill(1.0, 2, 2)
        C = fill(1.0, 2, 2)
        gemmt!(C, A, B, 0.0, 3.0; uplo=uplo)
        @test C == (uplo === :U ? [3.0 3.0; 1.0 3.0] : [3.0 1.0; 3.0 3.0])
        C = fill(NaN, 2, 2)
        gemmt!(C, A, B, 0.0, 0.0; uplo=uplo)
        @test if uplo === :U
            (C[1, 1] == C[1, 2] == C[2, 2] == 0)
        else
            (C[1, 1] == C[2, 1] == C[2, 2] == 0)
        end
    end
end

@testset "default thread count" begin
    @test Jabr.BLAS.get_num_threads() == 1
    @test_throws ArgumentError Jabr.BLAS.set_num_threads(0)
    A = rand(300, 200)
    B = rand(200, 250)
    ref = A * B
    try
        Jabr.BLAS.set_num_threads(4)
        @test Jabr.BLAS.get_num_threads() == 4
        for fam in FAMILIES
            X = fam.ColMajorMatrix(A)
            Y = fam.RowMajorMatrix(B)
            @test X * Y ≈ ref
            C = fam.RowMajorMatrix(zeros(300, 250))
            Jabr.mul!(C, X, Y)
            @test C ≈ ref
            # The cached workspace grew to the default thread count.
            key = (fam === Julia ? :jabr_workspace : :jabr_zig_workspace, Float64)
            @test task_local_storage(key).max_threads >= 4
        end
        @test Jabr.BLAS.gemm('N', 'N', A, B) ≈ ref
    finally
        Jabr.BLAS.set_num_threads(1)
    end
end

# Steady-state calls (workspace cached) must not allocate.
_nalloc(f::F, args...) where {F} = (f(args...); f(args...); @allocated f(args...))
@testset "allocation-free calls" begin
    n = 48
    for fam in FAMILIES, T in (Float64, ComplexF64)
        fam === Zig && !Zig.isavailable(T) && continue
        A = fam.ColMajorMatrix(rand(T, n, n))
        B = fam.RowMajorMatrix(rand(T, n, n))
        C = fam.ColMajorMatrix(zeros(T, n, n))
        M = rand(T, n, n)
        foreach(i -> M[i, i] += 4n, 1:n)
        D = fam.ColMajorMatrix(M)
        # Zig arrays combine only with Zig vectors.
        vec_ = fam === Zig ? ZigVector : identity
        x = vec_(rand(T, n))
        y = vec_(zeros(T, n))
        P = fam.PackedSymmetric(rand(T, n, n))
        # The Julia BLAS-3 kernels make a few small, size-independent
        # allocations per call (runtime-flag dispatch in the packers); the
        # Zig family and levels 1-2 allocate nothing.
        l3 = fam === Julia ? 512 : 0
        @test _nalloc(Jabr.mul!, C, A, B, one(T), zero(T)) <= l3
        @test _nalloc(Jabr.mul!, C, A', transpose(B), one(T), zero(T)) <= l3
        @test _nalloc(Jabr.mul!, C, symmetric(A, :L), B, one(T), zero(T)) <= l3
        @test _nalloc(Jabr.mul!, C, P, B, one(T), zero(T)) == 0
        @test _nalloc(Jabr.lmul!, lower(D), C) <= l3
        @test _nalloc(Jabr.ldiv!, unitupper(D), C) <= l3
        @test _nalloc(Jabr.mul!, y, A, x, one(T), zero(T)) == 0
        @test _nalloc(gemm!, C, A, B) <= l3
        @test _nalloc(syrk!, C, A) <= l3
        @test _nalloc(Jabr.BLAS.dot, x, x) == 0
        @test _nalloc(Jabr.BLAS.gemv!, 'N', one(T), A, x, zero(T), y) == 0
        @test _nalloc(Jabr.BLAS.axpy!, one(T), x, y) == 0
    end
    # Without AVX-512 the packed-B/direct-A panels are narrower, so n = 48
    # takes the triangular direct-A path (as on aarch64); it must not
    # allocate either. Forcing the flag off exercises it on any x86 host.
    JB = Jabr.JuliaBlas3
    old = JB._HAS_AVX512[]
    try
        JB._HAS_AVX512[] = false
        for T in (Float32, Float64), mk in (Julia.ColMajorMatrix, Julia.RowMajorMatrix)
            A = mk(rand(T, 48, 48))
            C = Julia.ColMajorMatrix(zeros(T, 48, 48))
            @test _nalloc(syrk!, C, A) == 0
        end
    finally
        JB._HAS_AVX512[] = old
    end
end

@testset "layout matrices take the packed SIMD path" begin
    for T in (Float32, Float64, ComplexF32, ComplexF64),
        M in (Julia.ColMajorMatrix, Julia.RowMajorMatrix)

        X = M(zeros(T, 5, 4))
        @test Jabr.JuliaBlas3._use_packed(T, Jabr._buf(X))
        @test Jabr.JuliaBlas3._use_packed(T, Jabr._buf(view(X, 2:4, 1:3)))
    end
end

if ZIG
    # Level-1 BLAS on whole Zig matrices runs in Zig: uniformly spaced
    # elements in one call, others (row-major, padded columns) per column.
    @testset "level-1 BLAS on Zig matrices runs in Zig" begin
        B = Jabr.BLAS
        for T in (Float64, ComplexF64)
            T === ComplexF64 && !Zig.isavailable(T) && continue
            M = rand(T, 4, 3)
            N = rand(T, 4, 3)
            mats = (
                "row-major" => (Zig.RowMajorMatrix(M), Zig.RowMajorMatrix(N)),
                "col-major" => (Zig.ColMajorMatrix(M), Zig.ColMajorMatrix(N)),
                "padded" => (
                    view(Zig.ColMajorMatrix(vcat(M, rand(T, 2, 3))), 1:4, :),
                    view(Zig.ColMajorMatrix(vcat(N, rand(T, 2, 3))), 1:4, :),
                ),
                "mixed" => (Zig.RowMajorMatrix(M), Zig.ColMajorMatrix(N)),
            )
            for (name, (X, Y)) in mats
                @testset "$T $name" begin
                    @test Zig._blas1(Val(:asum), vec(X)) !== Zig._NOZIG
                    @test B.dot(X, Y) ≈ B.dot(M, N)
                    @test B.dotu(X, Y) ≈ B.dotu(M, N)
                    @test B.nrm2(X) ≈ B.nrm2(M)
                    @test B.asum(X) ≈ B.asum(M)
                    @test B.iamax(X) == B.iamax(M)
                    @test_throws ArgumentError B.dot(X, N)   # plain: convert first
                    Y2 = copy(Y)
                    B.axpy!(T(2), X, Y2)
                    @test Y2 ≈ 2M + N
                    B.axpby!(T(2), X, T(3), Y2)
                    @test Y2 ≈ 2M + 3 * (2M + N)
                    X2 = copy(X)
                    B.scal!(T(3), X2)
                    @test X2 ≈ 3M
                end
            end
            # The first maximum wins across columns, also after a NaN.
            R = Zig.RowMajorMatrix(T[1 5; 5 2])
            @test B.iamax(R) == 2
            R = Zig.RowMajorMatrix(T[1 NaN; 2 7])
            @test B.iamax(R) == B.iamax(T[1 NaN; 2 7]) == 4
            # NaN wins over Inf in a per-column nrm2, as in a single scan;
            # several infinities give Inf in every path.
            @test isnan(B.nrm2(Zig.RowMajorMatrix(T[Inf 1; 2 NaN])))
            for I in (T[Inf 1; 2 Inf], T[Inf Inf; 2 1])
                @test B.nrm2(I) ==
                    B.nrm2(Zig.ColMajorMatrix(I)) ==
                    B.nrm2(Zig.RowMajorMatrix(I)) ==
                    Inf
            end
            # Strided element selections (`n, X, incx`), across columns too.
            for X in (Zig.ColMajorMatrix(M), Zig.RowMajorMatrix(M))
                @test Zig._blas1(Val(:asum), view(vec(X), 1:2:11)) !== Zig._NOZIG
                @test Zig._blas1(Val(:asum), view(vec(X), 12:-5:1)) !== Zig._NOZIG
                @test B.asum(6, X, 2) ≈ B.asum(6, M, 2)
                @test B.dot(6, X, 2, Zig.RowMajorMatrix(N), 2) ≈ B.dot(6, M, 2, N, 2)
                @test B.iamax(4, X, 3) == B.iamax(4, M, 3)
                Y2 = Zig.ColMajorMatrix(copy(N))
                B.axpy!(4, T(2), X, 3, Y2, 3)
                @test Y2 ≈ N + 2 * reshape([i % 3 == 1 ? M[i] : 0 for i in 1:12], 4, 3)
            end
            # Rows and columns of Zig matrices run in Zig too.
            for X in (Zig.ColMajorMatrix(M), Zig.RowMajorMatrix(M))
                c, r = view(X, :, 2), view(X, 3, :)
                @test Zig._vdesc(c) !== nothing && Zig._vdesc(r) !== nothing
                @test B.nrm2(c) ≈ B.nrm2(M[:, 2]) && B.asum(r) ≈ B.asum(M[3, :])
                @test B.dot(c, view(vec(Zig.RowMajorMatrix(N)), 1:4)) ≈
                    B.dot(M[:, 2], N[:, 1])
                @test c isa Zig.LayoutVector && r isa Zig.LayoutVector
                @test X[:, 2] isa Zig.LayoutVector && X[:, 2] == M[:, 2]
                @test X * view(X, 1, 1:3) ≈ M * M[1, :]
            end
            # Results that cannot be Zig matrices are plain `Matrix`es.
            @test map(x -> x > 0, Zig.ColMajorMatrix(real(M))) isa Matrix{Bool}
            @test similar(Zig.ColMajorMatrix(M), Int) isa Matrix{Int}
            # A zero-step selection is not a vector the kernels take.
            Z0 = view(vec(Zig.RowMajorMatrix(M)), StepRangeLen(1, 0, 3))
            @test_throws ArgumentError B.nrm2(Z0)   # Zig matrices: Zig kernels only
            @test_throws ArgumentError B.scal!(T(2), Z0)   # zero-stride destination
            Z1 = view(vec(Zig.RowMajorMatrix(M)), StepRangeLen(2, 0, 1))
            @test B.nrm2(Z1) ≈ abs(M[2]) && B.iamax(Z1) == 1
            # Packed triangles stored in a Zig matrix reach the Zig kernels.
            @test Zig._pdesc(vec(Zig.ColMajorMatrix(rand(T, 6, 1)))) !== nothing
        end
    end
end

end # module
