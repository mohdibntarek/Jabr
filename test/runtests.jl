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

# CI runs the suite as parallel jobs, one per JABR_TEST_GROUP; without it
# (or with "all") everything runs. "<port>-real"/"<port>-complex" split the
# long triangular and structured ports by element type.
const JABR_TEST_GROUPS = (
    "core",
    "factorizations",
    "sparse",
    "blas",
    "triangular-real",
    "triangular-complex",
    "structured-real",
    "structured-complex",
    "aqua",
    "jet",
)
const JABR_TEST_GROUP = get(ENV, "JABR_TEST_GROUP", "all")
JABR_TEST_GROUP == "all" ||
    JABR_TEST_GROUP in JABR_TEST_GROUPS ||
    error("unknown JABR_TEST_GROUP=$JABR_TEST_GROUP; use one of $(JABR_TEST_GROUPS) or all")
jabr_group(g) = JABR_TEST_GROUP == "all" || JABR_TEST_GROUP == g
# Element types of the split `port` that the current group runs.
function jabr_eltypes(port, Ts)
    return Tuple(T for T in Ts if jabr_group(port * (T <: Complex ? "-complex" : "-real")))
end

# CI builds libjabr and sets JABR_REQUIRE_ZIG=1 so the Zig-backend tests
# cannot be skipped silently.
# CI builds `zig_types = ["all"]`, so every scalar type must be compiled
# (the Zig factorization/BLAS suites skip types that are missing).
if get(ENV, "JABR_REQUIRE_ZIG", "") == "1"
    @testset "libjabr is available" begin
        @test Jabr.Zig.isavailable()
        @test Jabr.Zig.compiled_types() == collect(Jabr._ZIG_TYPE_TAGS)
    end
end

if jabr_group("core")
    include("core.jl")
    include("coverage_matrix.jl")
    include("blas3_extended.jl")
    include("api.jl")
    include("layout.jl")
    include("zig_types.jl")
end

if jabr_group("factorizations")
    include("factorizations.jl")
    include("spectral.jl")
end

# Run the sparse suite in its own group and alongside factorizations so CI
# covers it without a separate matrix entry.
if jabr_group("sparse") || JABR_TEST_GROUP == "factorizations"
    include("sparse.jl")
end

# Ports of LinearAlgebra's BLAS-level test suites, run against both Jabr
# backends (the Zig parts are skipped when libjabr is not built).
jabr_group("core") && include("linalg/matmul.jl")
if jabr_group("blas")
    include("linalg/blas.jl")
    include("zig_blas.jl")
    include("linalg/symmetric.jl")
end
(jabr_group("triangular-real") || jabr_group("triangular-complex")) &&
    include("linalg/triangular.jl")
(jabr_group("structured-real") || jabr_group("structured-complex")) &&
    include("linalg/structured.jl")

if jabr_group("aqua")
    include("aqua.jl")
end

if jabr_group("jet")
    include("jet.jl")
end
