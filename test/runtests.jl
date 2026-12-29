using Test
using Jabr

const JB = Jabr.JuliaBlas3

# ---------------------------------------------------------------------------
# Deterministic test data and reference kernels (no dependencies)
# ---------------------------------------------------------------------------

function fill_data!(x::Vector{T}, seed::Int) where {T}
    for i in eachindex(x)
        x[i] = T(sin(1.7 * i + 3.1 * seed) + 0.25 * cos(0.9 * i - 0.7 * seed))
    end
    return x
end

function rand_vec(::Type{T}, len::Int, seed::Int) where {T}
    return fill_data!(Vector{T}(undef, len), seed)
end

function identity_like(::Type{T}, n::Int) where {T}
    a = zeros(T, n * n)
    for i in 0:(n - 1)
        a[i * n + i + 1] = one(T)
    end
    return a
end

function spd_rowmajor(::Type{T}, n::Int, seed::Int) where {T}
    b = rand_vec(T, n * n, seed)
    a = zeros(T, n * n)
    for i in 0:(n - 1), j in 0:(n - 1)
        s = zero(T)
        for q in 0:(n - 1)
            s += b[i * n + q + 1] * b[j * n + q + 1]
        end
        a[i * n + j + 1] = s
    end
    for i in 0:(n - 1)
        a[i * n + i + 1] += T(n)
    end
    return a
end

function lower_tri(::Type{T}, n::Int, seed::Int) where {T}
    a = rand_vec(T, n * n, seed)
    for i in 0:(n - 1)
        a[i * n + i + 1] += T(4 * n)
        for j in (i + 1):(n - 1)
            a[i * n + j + 1] = zero(T)
        end
    end
    return a
end

function upper_tri(::Type{T}, n::Int, seed::Int) where {T}
    a = rand_vec(T, n * n, seed)
    for i in 0:(n - 1)
        a[i * n + i + 1] += T(4 * n)
        for j in 0:(i - 1)
            a[i * n + j + 1] = zero(T)
        end
    end
    return a
end

function ref_gemm!(C, ldc, A, lda, B, ldb, m, n, k, alpha, beta)
    for i in 0:(m - 1), j in 0:(n - 1)
        s = zero(eltype(C))
        for q in 0:(k - 1)
            s += A[i * lda + q + 1] * B[q * ldb + j + 1]
        end
        idx = i * ldc + j + 1
        C[idx] = beta == 0 ? alpha * s : alpha * s + beta * C[idx]
    end
    return C
end

function ref_gemm_nt!(C, ldc, A, lda, B, ldb, m, n, k, alpha, beta)
    for i in 0:(m - 1), j in 0:(n - 1)
        s = zero(eltype(C))
        for q in 0:(k - 1)
            s += A[i * lda + q + 1] * B[j * ldb + q + 1]
        end
        idx = i * ldc + j + 1
        C[idx] = beta == 0 ? alpha * s : alpha * s + beta * C[idx]
    end
    return C
end

function ref_syrk_lower!(C, ldc, A, lda, n, k, alpha, beta)
    for i in 0:(n - 1), j in 0:i
        s = zero(eltype(C))
        for q in 0:(k - 1)
            s += A[i * lda + q + 1] * A[j * lda + q + 1]
        end
        idx = i * ldc + j + 1
        C[idx] = beta == 0 ? alpha * s : alpha * s + beta * C[idx]
    end
    return C
end

@testset "JuliaBlas3" begin
    for T in (Float64, Float32)
        tol = T === Float64 ? 1e-9 : 1e-4
        ws = JB.Workspace(T)

        # GEMM NN with edge sizes, leading dimensions and alpha/beta variants.
        for (m, n, k, ld_pad) in ((1, 1, 1, 0), (7, 13, 9, 3), (37, 53, 29, 5), (70, 64, 65, 0))
            lda = k + ld_pad; ldb = n + ld_pad; ldc = n + ld_pad
            A = rand_vec(T, m * lda, 10 + m)
            B = rand_vec(T, k * ldb, 20 + n)
            C = rand_vec(T, m * ldc, 30 + k)
            Cref = copy(C)
            JB.gemm_nn!(ws, C, ldc, A, lda, B, ldb, m, n, k, T(1.25), T(0.75))
            ref_gemm!(Cref, ldc, A, lda, B, ldb, m, n, k, T(1.25), T(0.75))
            @test isapprox(C, Cref; atol=tol, rtol=tol)

            C0 = copy(C)
            JB.gemm_nn!(ws, C0, ldc, A, lda, B, ldb, m, n, k, T(0), T(0.5))
            for i in 0:(m - 1), j in 0:(n - 1)
                idx = i * ldc + j + 1
                @test isapprox(C0[idx], T(0.5) * C[idx]; atol=tol, rtol=tol)
            end
        end

        # GEMM NT.
        for (m, n, k, ld_pad) in ((1, 1, 1, 0), (5, 7, 9, 4), (31, 27, 19, 3))
            lda = k + ld_pad; ldb = k + ld_pad; ldc = n + ld_pad
            A = rand_vec(T, m * lda, 41 + m)
            B = rand_vec(T, n * ldb, 51 + n)
            C = rand_vec(T, m * ldc, 61 + k)
            Cref = copy(C)
            JB.gemm_nt!(ws, C, ldc, A, lda, B, ldb, m, n, k, T(0.9), T(-0.2))
            ref_gemm_nt!(Cref, ldc, A, lda, B, ldb, m, n, k, T(0.9), T(-0.2))
            @test isapprox(C, Cref; atol=tol, rtol=tol)
        end

        # SYRK lower: upper triangle must remain untouched.
        for (n, k, ld_pad) in ((1, 1, 0), (9, 7, 3), (33, 21, 4), (70, 40, 0))
            lda = k + ld_pad; ldc = n + ld_pad
            A = rand_vec(T, n * lda, 71 + n)
            C = rand_vec(T, n * ldc, 81 + k)
            upper_before = Dict{Tuple{Int,Int},T}()
            for i in 0:(n - 1), j in (i + 1):(n - 1)
                upper_before[(i, j)] = C[i * ldc + j + 1]
            end
            Cref = copy(C)
            JB.syrk_lower!(ws, C, ldc, A, lda, n, k, T(1.3), T(0.4))
            ref_syrk_lower!(Cref, ldc, A, lda, n, k, T(1.3), T(0.4))
            @test isapprox(C, Cref; atol=tol, rtol=tol)
            for ((i, j), v) in upper_before
                @test C[i * ldc + j + 1] == v
            end
        end

        # TRSM lower/upper solve residuals and alpha scaling.
        for (n, nrhs, ld_pad) in ((1, 1, 0), (7, 3, 2), (33, 9, 3), (70, 13, 0))
            ldl = n + ld_pad; ldx = nrhs + ld_pad
            L = lower_tri(T, n, 100 + n)
            if ld_pad != 0
                Lpad = zeros(T, n * ldl)
                for i in 0:(n - 1), j in 0:(n - 1)
                    Lpad[i * ldl + j + 1] = L[i * n + j + 1]
                end
                L = Lpad
            end
            X0 = rand_vec(T, n * ldx, 110 + nrhs)
            X = copy(X0)
            alpha = T(0.75)
            JB.trsm_lower!(ws, L, ldl, X, ldx, n, nrhs, alpha)
            worst = 0.0
            for i in 0:(n - 1), c in 0:(nrhs - 1)
                s = zero(T)
                for j in 0:i
                    s += L[i * ldl + j + 1] * X[j * ldx + c + 1]
                end
                orig = alpha * X0[i * ldx + c + 1]
                worst = max(worst, abs(s - orig) / (1 + abs(orig)))
            end
            @test worst <= (T === Float64 ? 1e-13 : 1e-5)

            U = upper_tri(T, n, 120 + n)
            if ld_pad != 0
                Upad = zeros(T, n * ldl)
                for i in 0:(n - 1), j in 0:(n - 1)
                    Upad[i * ldl + j + 1] = U[i * n + j + 1]
                end
                U = Upad
            end
            X = copy(X0)
            JB.trsm_upper!(ws, U, ldl, X, ldx, n, nrhs, alpha)
            worst = 0.0
            for i in 0:(n - 1), c in 0:(nrhs - 1)
                s = zero(T)
                for j in i:(n - 1)
                    s += U[i * ldl + j + 1] * X[j * ldx + c + 1]
                end
                orig = alpha * X0[i * ldx + c + 1]
                worst = max(worst, abs(s - orig) / (1 + abs(orig)))
            end
            @test worst <= (T === Float64 ? 1e-13 : 1e-5)
        end

        # Zero dimensions are valid no-ops.
        @test isempty(JB.gemm_nn!(ws, T[], 1, T[], 1, T[], 1, 0, 0, 0))
        @test isempty(JB.syrk_lower!(ws, T[], 1, T[], 1, 0, 0))
    end
end

@testset "Generic scalars" begin
    T = BigFloat
    tol = big"1e-40"
    ws = JB.Workspace(T, 1)

    # GEMM NN / NT
    for (m, n, k) in ((1, 1, 1), (5, 4, 3), (13, 11, 7))
        A = rand_vec(T, m * k, 10 + m)
        B = rand_vec(T, k * n, 20 + n)
        C = rand_vec(T, m * n, 30 + k)
        Cref = copy(C)
        JB.gemm_nn!(ws, C, n, A, k, B, n, m, n, k, T(1.2), T(-0.3))
        ref_gemm!(Cref, n, A, k, B, n, m, n, k, T(1.2), T(-0.3))
        @test isapprox(C, Cref; atol=tol, rtol=tol)

        Bnt = rand_vec(T, n * k, 40 + n)
        C = rand_vec(T, m * n, 50 + k)
        Cref = copy(C)
        JB.gemm_nt!(ws, C, n, A, k, Bnt, k, m, n, k, T(0.8), T(0.4))
        ref_gemm_nt!(Cref, n, A, k, Bnt, k, m, n, k, T(0.8), T(0.4))
        @test isapprox(C, Cref; atol=tol, rtol=tol)
    end

    # SYRK lower
    n, k = 7, 5
    A = rand_vec(T, n * k, 60)
    C = rand_vec(T, n * n, 61)
    Cref = copy(C)
    JB.syrk_lower!(ws, C, n, A, k, n, k, T(1.1), T(0.6))
    ref_syrk_lower!(Cref, n, A, k, n, k, T(1.1), T(0.6))
    @test isapprox(C, Cref; atol=tol, rtol=tol)

    # TRSM lower / upper
    n, nrhs = 7, 3
    L = lower_tri(T, n, 62)
    X0 = rand_vec(T, n * nrhs, 63)
    X = copy(X0)
    alpha = T(0.75)
    JB.trsm_lower!(ws, L, n, X, nrhs, n, nrhs, alpha)
    for i in 0:(n - 1), c in 0:(nrhs - 1)
        s = zero(T)
        for j in 0:i
            s += L[i * n + j + 1] * X[j * nrhs + c + 1]
        end
        @test abs(s - alpha * X0[i * nrhs + c + 1]) < tol * (1 + abs(s))
    end
    U = upper_tri(T, n, 64)
    X = copy(X0)
    JB.trsm_upper!(ws, U, n, X, nrhs, n, nrhs, alpha)
    for i in 0:(n - 1), c in 0:(nrhs - 1)
        s = zero(T)
        for j in i:(n - 1)
            s += U[i * n + j + 1] * X[j * nrhs + c + 1]
        end
        @test abs(s - alpha * X0[i * nrhs + c + 1]) < tol * (1 + abs(s))
    end

end

@testset "Threaded execution" begin
    for T in (Float64, Float32)
        # Each worker computes whole row blocks in the same order as the
        # serial path, so threaded results must be bitwise identical.
        ws1 = JB.Workspace(T, 1)
        ws4 = JB.Workspace(T, 4)

        # GEMM
        m, n, k = 131, 127, 119
        A = rand_vec(T, m * k, 200 + m)
        B = rand_vec(T, k * n, 210 + n)
        C1 = zeros(T, m * n); C4 = zeros(T, m * n)
        JB.gemm_nn!(ws1, C1, n, A, k, B, n, m, n, k, T(1.1), T(0); threads=1)
        JB.gemm_nn!(ws4, C4, n, A, k, B, n, m, n, k, T(1.1), T(0); threads=4)
        @test C1 == C4

        # SYRK
        nn, kk = 137, 61
        A2 = rand_vec(T, nn * kk, 220)
        S1 = rand_vec(T, nn * nn, 221); S4 = copy(S1)
        JB.syrk_lower!(ws1, S1, nn, A2, kk, nn, kk, T(1.2), T(0.5); threads=1)
        JB.syrk_lower!(ws4, S4, nn, A2, kk, nn, kk, T(1.2), T(0.5); threads=4)
        @test S1 == S4

        # TRSM (trailing GEMM updates span several MC blocks, so threads run)
        n2, nrhs = 3 * JB.NB_TRSM + 7, 13
        L = lower_tri(T, n2, 230)
        U = upper_tri(T, n2, 231)
        X0 = rand_vec(T, n2 * nrhs, 232)
        X1 = copy(X0); X4 = copy(X0)
        JB.trsm_lower!(ws1, L, n2, X1, nrhs, n2, nrhs, T(1); threads=1)
        JB.trsm_lower!(ws4, L, n2, X4, nrhs, n2, nrhs, T(1); threads=4)
        @test X1 == X4
        X1 = copy(X0); X4 = copy(X0)
        JB.trsm_upper!(ws1, U, n2, X1, nrhs, n2, nrhs, T(1); threads=1)
        JB.trsm_upper!(ws4, U, n2, X4, nrhs, n2, nrhs, T(1); threads=4)
        @test X1 == X4

        # Thread-argument validation
        @test_throws ArgumentError JB.gemm_nn!(ws1, C1, n, A, k, B, n, m, n, k, T(1), T(0); threads=4)
        @test_throws ArgumentError JB.gemm_nn!(ws4, C1, n, A, k, B, n, m, n, k, T(1), T(0); threads=0)
    end

    # Generic scalar path also accepts threaded workspaces.
    T = BigFloat
    ws1 = JB.Workspace(T, 1)
    ws4 = JB.Workspace(T, 4)
    m, n, k = 7, 5, 3
    A = rand_vec(T, m * k, 250)
    B = rand_vec(T, k * n, 251)
    C1 = zeros(T, m * n); C4 = zeros(T, m * n)
    JB.gemm_nn!(ws1, C1, n, A, k, B, n, m, n, k, T(1), T(0); threads=1)
    JB.gemm_nn!(ws4, C4, n, A, k, B, n, m, n, k, T(1), T(0); threads=4)
    @test C1 == C4
end

@testset "TRSM alpha = 0 zero-fills X for every scalar type" begin
    for T in (Float64, Float32, Float16, BigFloat)
        ws = JB.Workspace(T, 1)
        n, nrhs = 3, 2
        L = T[2, 0, 0, 1, 3, 0, 1, 1, 4]
        for f in (JB.trsm_lower!, JB.trsm_upper!)
            X = T[NaN, Inf, -Inf, 1, NaN, 2]
            f(ws, L, n, X, nrhs, n, nrhs, T(0))
            @test all(iszero, X)
        end
    end
end

@testset "Non-contiguous inputs take the generic path" begin
    for T in (Float64, Float32)
        ws = JB.Workspace(T, 1)
        m, n, k = 9, 7, 5
        A = rand_vec(T, m * k, 300); B = rand_vec(T, k * n, 301)
        Abuf = zeros(T, 2 * m * k); Abuf[1:2:end] .= A
        Av = view(Abuf, 1:2:length(Abuf))
        Cref = zeros(T, m * n); C = zeros(T, m * n)
        ref_gemm!(Cref, n, A, k, B, n, m, n, k, one(T), zero(T))
        JB.gemm_nn!(ws, C, n, Av, k, B, n, m, n, k)
        @test isapprox(C, Cref; rtol=sqrt(eps(T)))

        # Strided output buffer.
        Cbuf = zeros(T, 3 * m * n); Cv = view(Cbuf, 1:3:length(Cbuf))
        JB.gemm_nn!(ws, Cv, n, A, k, B, n, m, n, k)
        @test isapprox(collect(Cv), Cref; rtol=sqrt(eps(T)))
        @test all(iszero, Cbuf[2:3:end]) && all(iszero, Cbuf[3:3:end])

        # Contiguous views still work (and may use the SIMD path).
        C .= 0
        JB.gemm_nn!(ws, view(C, 1:length(C)), n, view(A, :), k, B, n, m, n, k)
        @test isapprox(C, Cref; rtol=sqrt(eps(T)))
    end
end

@testset "Complex scalars use the packed path" begin
    T = ComplexF64
    ws = JB.Workspace(T, 1)
    m, n, k = 4, 3, 5
    A = T[complex(sin(i), cos(i)) for i in 1:(m * k)]
    B = T[complex(cos(i), sin(2i)) for i in 1:(k * n)]
    C = zeros(T, m * n); Cref = zeros(T, m * n)
    ref_gemm!(Cref, n, A, k, B, n, m, n, k, one(T), zero(T))
    JB.gemm_nn!(ws, C, n, A, k, B, n, m, n, k)          # default alpha/beta
    @test isapprox(C, Cref; rtol=1e-12)
    JB.gemm_nn!(ws, C, n, A, k, B, n, m, n, k, T(2, 1), T(0))
    @test isapprox(C, T(2, 1) .* Cref; rtol=1e-12)

    nn, nrhs = 4, 2
    L = zeros(T, nn * nn)
    for i in 0:(nn - 1), j in 0:i
        L[i * nn + j + 1] = i == j ? T(3, 1) : T(0.1 * (i + j), 0.2)
    end
    Xt = T[complex(i, -i) for i in 1:(nn * nrhs)]
    X = zeros(T, nn * nrhs)
    for i in 0:(nn - 1), c in 0:(nrhs - 1), j in 0:i
        X[i * nrhs + c + 1] += L[i * nn + j + 1] * Xt[j * nrhs + c + 1]
    end
    JB.trsm_lower!(ws, L, nn, X, nrhs, nn, nrhs)
    @test isapprox(X, Xt; rtol=1e-12)
end

@testset "TRSM validates threads even for empty problems" begin
    ws = JB.Workspace(Float64, 1)
    @test_throws ArgumentError JB.trsm_lower!(ws, [1.0], 1, Float64[], 1, 0, 1, 1.0; threads=0)
    @test_throws ArgumentError JB.trsm_upper!(ws, [1.0], 1, Float64[], 1, 0, 1, 1.0; threads=2)
end

include("coverage_matrix.jl")
include("blas3_extended.jl")
include("api.jl")
# CI builds libjabr and sets JABR_REQUIRE_ZIG=1 so the Zig-backend tests
# below cannot be skipped silently.
if get(ENV, "JABR_REQUIRE_ZIG", "") == "1"
    @testset "libjabr is available" begin
        @test Jabr.Zig.isavailable()
    end
end

include("layout.jl")

# Ports of LinearAlgebra's BLAS-level test suites, run against both Jabr
# backends (the Zig parts are skipped when libjabr is not built).
include("linalg/blas.jl")
include("linalg/matmul.jl")
include("linalg/triangular.jl")
include("linalg/symmetric.jl")
include("linalg/structured.jl")
