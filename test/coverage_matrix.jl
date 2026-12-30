# Systematic coverage matrix for the Julia BLAS-3 kernels.
#
# Every public kernel is exercised across:
#   - element types: Float64/Float32/ComplexF64/ComplexF32 (packed SIMD path),
#     Float16/BigFloat (generic path), and strided views (generic path);
#   - threads = 1 and 4 (workspace sized for 4);
#   - shapes hitting empty dims, microkernel edge tiles, and multiple
#     MC/NC/KC/NB_TRSM blocks;
#   - alpha/beta ∈ {0, 1, other} including the k = 0 / alpha = 0 scaling paths;
#   - padded leading dimensions, checking that padding is never written.
#
# Results are compared with straightforward reference loops evaluated in a
# wider type.

const NB = JB.NB_TRSM
const SENTINEL = 7

widetype(::Type{T}) where {T<:Complex} = ComplexF64
widetype(::Type{BigFloat}) = BigFloat
widetype(::Type{T}) where {T} = Float64

covtol(::Type{Float64}) = 1e-11
covtol(::Type{Float32}) = 1e-5
covtol(::Type{ComplexF32}) = 1e-5
covtol(::Type{Float16}) = 3e-2
covtol(::Type{BigFloat}) = 1e-60
covtol(::Type{ComplexF64}) = 1e-11

simd_type(::Type{T}) where {T} = T === Float64 || T === Float32

function covdata(::Type{T}, len::Int, seed::Int) where {T}
    x = Vector{T}(undef, len)
    for i in 1:len
        re = sin(1.3 * i + 2.1 * seed) + 0.25 * cos(0.7 * i - seed)
        x[i] = T <: Complex ? T(re, cos(0.9 * i + seed)) : T(re)
    end
    return x
end

# Optionally wrap a buffer in a stride-2 view (forces the generic path).
function maybe_strided(x::Vector{T}, strided::Bool) where {T}
    strided || return x
    buf = fill(T(SENTINEL), 2 * length(x))
    buf[1:2:end] .= x
    return view(buf, 1:2:length(buf))
end

# Fill a row-major buffer whose rows are padded out to `ld`.
function padded(::Type{T}, rows::Int, cols::Int, ld::Int, seed::Int) where {T}
    x = fill(T(SENTINEL), max(rows * ld, 1))
    d = covdata(T, rows * cols, seed)
    for i in 0:(rows - 1), j in 0:(cols - 1)
        x[i * ld + j + 1] = d[i * cols + j + 1]
    end
    return x
end

# For strided outputs, the parent's interleaved gap entries must be untouched.
gaps_intact(x::Vector) = true
gaps_intact(x::SubArray) = all(==(SENTINEL), parent(x)[2:2:end])

function padding_intact(x, rows, cols, ld)
    return all(x[i * ld + j + 1] == SENTINEL for i in 0:(rows - 1) for j in cols:(ld - 1))
end

function close_enough(got, want, ::Type{T}) where {T}
    isempty(want) && return true
    scale = 1 + maximum(abs, want)
    return maximum(abs.(widetype(T).(got) .- want)) <= covtol(T) * scale
end

const SMALL_GEMM = (
    (0, 3, 2), (3, 0, 3), (3, 4, 0), (1, 1, 1), (5, 3, 2), (7, 17, 9), (13, 11, 6)
)
const SMALL_SYRK = ((0, 3), (3, 0), (1, 1), (5, 3), (7, 9), (13, 4))
const SMALL_TRSM = ((0, 3), (3, 0), (1, 1), (5, 3), (9, 2))

function big_shapes(::Type{T}) where {T}
    mc, nc, kc = JB._mc(T), JB._nc(T), JB._kc(T)
    # (mc + 7, nc + 9, kc + 5) crosses the MC, NC and KC boundaries in one call.
    big_gemm = (
        (mc + 7, 13, 9),
        (13, nc + 9, 9),
        (13, 17, kc + 5),
        (128, 256, 128),
        (mc + 7, nc + 9, kc + 5),
    )
    big_syrk = ((mc + 7, 13), (nc + 9, 1), (13, kc + 3), (256, 63))
    # (NB + 5, nc + 5): left-side threaded TRSM/TRMM with nrhs > NC (multi-chunk).
    big_trsm = ((NB + 5, 13), (3 * NB + 7, 9), (3 * NB + 7, 64), (NB + 5, nc + 5))
    return big_gemm, big_syrk, big_trsm
end
const AB_SMALL = ((1.0, 0.0), (1.0, 1.0), (-0.5, 0.5), (0.0, 0.0), (0.0, 1.0), (0.0, 0.5))
const AB_BIG = ((1.0, 0.0), (-0.5, 0.5))

function check_gemm(::Type{T}, transpose_b, m, n, k, alpha, beta, nt, ws, strided) where {T}
    ldc, lda = n + 2, k + 1
    ldb = transpose_b ? k + 3 : n + 3
    brows, bcols = transpose_b ? (n, k) : (k, n)
    A = padded(T, m, k, lda, 11)
    B = padded(T, brows, bcols, ldb, 12)
    C = padded(T, m, n, ldc, 13)
    if iszero(beta)   # beta = 0 must overwrite, even NaN
        for i in 0:(m - 1), j in 0:(n - 1)
            C[i * ldc + j + 1] = T(NaN)
        end
    end
    W = widetype(T)
    Cref = W.(C)
    refbeta = iszero(beta) ? 0 : W(beta)
    (transpose_b ? ref_gemm_nt! : ref_gemm!)(
        Cref, ldc, W.(A), lda, W.(B), ldb, m, n, k, W(alpha), refbeta
    )
    Cin = maybe_strided(C, strided)
    Ain = maybe_strided(A, strided)
    Bin = maybe_strided(B, strided)
    A0 = copy(parent(Ain))
    B0 = copy(parent(Bin))
    f = transpose_b ? JB.gemm_nt! : JB.gemm_nn!
    f(ws, Cin, ldc, Ain, lda, Bin, ldb, m, n, k, T(alpha), T(beta); threads=nt)
    isequal(parent(Ain), A0) && isequal(parent(Bin), B0) || return false   # inputs untouched
    Cout = collect(Cin)
    idx = [i * ldc + j + 1 for i in 0:(m - 1) for j in 0:(n - 1)]
    return close_enough(Cout[idx], Cref[idx], T) &&
           padding_intact(Cout, m, n, ldc) &&
           gaps_intact(Cin)
end

function check_syrk(::Type{T}, n, k, alpha, beta, nt, ws, strided) where {T}
    ldc, lda = n + 2, k + 1
    A = padded(T, n, k, lda, 21)
    C = padded(T, n, n, ldc, 22)
    if iszero(beta)
        for i in 0:(n - 1), j in 0:i
            C[i * ldc + j + 1] = T(NaN)
        end
    end
    C0 = copy(C)
    W = widetype(T)
    Cref = W.(C)
    ref_syrk_lower!(Cref, ldc, W.(A), lda, n, k, W(alpha), iszero(beta) ? 0 : W(beta))
    Cin = maybe_strided(C, strided)
    Ain = maybe_strided(A, strided)
    A0 = copy(parent(Ain))
    JB.syrk_lower!(ws, Cin, ldc, Ain, lda, n, k, T(alpha), T(beta); threads=nt)
    isequal(parent(Ain), A0) || return false   # input untouched
    Cout = collect(Cin)
    lower = [i * ldc + j + 1 for i in 0:(n - 1) for j in 0:i]
    upper = [i * ldc + j + 1 for i in 0:(n - 1) for j in (i + 1):(ldc - 1)]
    return close_enough(Cout[lower], Cref[lower], T) &&
           isequal(Cout[upper], C0[upper]) &&
           gaps_intact(Cin)
end

function check_trsm(::Type{T}, upper, n, nrhs, alpha, nt, ws, strided) where {T}
    ldl, ldx = n + 1, nrhs + 2
    L = padded(T, n, n, ldl, 31)
    for i in 0:(n - 1), j in 0:(n - 1)
        if (upper && j < i) || (!upper && j > i)
            L[i * ldl + j + 1] = T(SENTINEL)   # must never be read
        elseif i == j
            L[i * ldl + j + 1] += T(4)
        else
            L[i * ldl + j + 1] /= T(n)
        end
    end
    W = widetype(T)
    Xt = covdata(W, n * nrhs, 32)
    # X = T(alpha)^-1 * tri(L) * Xt so the solve returns Xt (or 0 if alpha = 0).
    X = fill(T(SENTINEL), max(n * ldx, 1))
    for i in 0:(n - 1), c in 0:(nrhs - 1)
        s = zero(W)
        for j in (upper ? (i:(n - 1)) : (0:i))
            s += W(L[i * ldl + j + 1]) * Xt[j * nrhs + c + 1]
        end
        X[i * ldx + c + 1] = iszero(alpha) ? T(NaN) : T(s / W(alpha))
    end
    Xin = maybe_strided(X, strided)
    Lin = maybe_strided(L, strided)
    L0 = copy(parent(Lin))
    f = upper ? JB.trsm_upper! : JB.trsm_lower!
    f(ws, Lin, ldl, Xin, ldx, n, nrhs, T(alpha); threads=nt)
    isequal(parent(Lin), L0) || return false   # input untouched
    Xout = collect(Xin)
    idx = [i * ldx + c + 1 for i in 0:(n - 1) for c in 0:(nrhs - 1)]
    want = iszero(alpha) ? zeros(W, length(idx)) : Xt
    ok =
        isempty(idx) ||
        maximum(abs.(W.(Xout[idx]) .- want)) <= covtol(T) * (1 + maximum(abs, want))
    return ok && padding_intact(Xout, n, nrhs, ldx) && gaps_intact(Xin)
end

@testset "Coverage matrix" begin
    if get(ENV, "JABR_REQUIRE_THREADS", "") == "1"
        # Multi-threaded cases only exercise the threaded code when Julia
        # actually has threads; this repo's CI sets JULIA_NUM_THREADS=4 and
        # JABR_REQUIRE_THREADS=1 (generic CI=true runners are not affected).
        @test Threads.nthreads() >= 4
    elseif Threads.nthreads() < 4
        @warn "Coverage matrix running with $(Threads.nthreads()) Julia thread(s); threaded paths are only partially exercised. Use `julia -t4`."
    end

    variants = [
        (Float64, false),
        (Float32, false),
        (Float64, true),
        (Float32, true),
        (ComplexF64, false),
        (ComplexF32, false),
        (ComplexF64, true),
        (Float16, false),
        (BigFloat, false),
    ]
    for (T, strided) in variants, nt in (1, 4)
        ws = JB.Workspace(T, 4)
        big = (simd_type(T) || T === ComplexF64 || T === ComplexF32) && !strided
        big_gemm, big_syrk, big_trsm = big ? big_shapes(T) : ((), (), ())
        label = "$T$(strided ? " strided" : "") threads=$nt"
        @testset "$label" begin
            for transpose_b in (false, true)
                for (m, n, k) in SMALL_GEMM, (alpha, beta) in AB_SMALL
                    @test check_gemm(T, transpose_b, m, n, k, alpha, beta, nt, ws, strided)
                end
                big || continue
                for (m, n, k) in big_gemm, (alpha, beta) in AB_BIG
                    @test check_gemm(T, transpose_b, m, n, k, alpha, beta, nt, ws, strided)
                end
            end
            for (n, k) in SMALL_SYRK, (alpha, beta) in AB_SMALL
                @test check_syrk(T, n, k, alpha, beta, nt, ws, strided)
            end
            if big
                for (n, k) in big_syrk, (alpha, beta) in AB_BIG
                    @test check_syrk(T, n, k, alpha, beta, nt, ws, strided)
                end
            end
            for upper in (false, true), alpha in (1.0, 0.0, -0.5)
                for (n, nrhs) in SMALL_TRSM
                    @test check_trsm(T, upper, n, nrhs, alpha, nt, ws, strided)
                end
                big || continue
                for (n, nrhs) in big_trsm
                    @test check_trsm(T, upper, n, nrhs, alpha, nt, ws, strided)
                end
            end
        end
    end
end

@testset "Argument validation" begin
    T = Float64
    ws = JB.Workspace(T, 2)
    v = zeros(T, 16)
    for f in (JB.gemm_nn!, JB.gemm_nt!)
        @test_throws ArgumentError f(ws, v, 2, v, 2, v, 2, -1, 2, 2)
        @test_throws DimensionMismatch f(ws, v, 1, v, 2, v, 2, 2, 2, 2)   # ldc < n
        @test_throws DimensionMismatch f(ws, v, 2, v, 1, v, 2, 2, 2, 2)   # lda < k
        @test_throws DimensionMismatch f(ws, v, 2, v, 2, v, 1, 2, 2, 2)   # ldb too small
        @test_throws DimensionMismatch f(ws, zeros(T, 3), 2, v, 2, v, 2, 2, 2, 2)
        @test_throws DimensionMismatch f(ws, v, 2, zeros(T, 3), 2, v, 2, 2, 2, 2)
        @test_throws DimensionMismatch f(ws, v, 2, v, 2, zeros(T, 3), 2, 2, 2, 2)
        @test_throws ArgumentError f(ws, v, 2, v, 2, v, 2, 2, 2, 2; threads=0)
        @test_throws ArgumentError f(ws, v, 2, v, 2, v, 2, 2, 2, 2; threads=3)
        # Overflowing ld must not wrap past the buffer-length check.
        @test_throws DimensionMismatch f(ws, v, typemax(Int) ÷ 2 + 1, v, 2, v, 2, 3, 2, 2)
    end
    @test_throws ArgumentError JB.syrk_lower!(ws, v, 2, v, 2, -1, 2)
    @test_throws DimensionMismatch JB.syrk_lower!(ws, v, 1, v, 2, 2, 2)
    @test_throws DimensionMismatch JB.syrk_lower!(ws, v, 2, v, 1, 2, 2)
    @test_throws DimensionMismatch JB.syrk_lower!(ws, zeros(T, 3), 2, v, 2, 2, 2)
    @test_throws DimensionMismatch JB.syrk_lower!(ws, v, 2, zeros(T, 3), 2, 2, 2)
    @test_throws ArgumentError JB.syrk_lower!(ws, v, 2, v, 2, 2, 2; threads=3)
    for f in (JB.trsm_lower!, JB.trsm_upper!)
        @test_throws ArgumentError f(ws, v, 2, v, 2, -1, 2)
        @test_throws DimensionMismatch f(ws, v, 1, v, 2, 2, 2)
        @test_throws DimensionMismatch f(ws, v, 2, v, 1, 2, 2)
        @test_throws DimensionMismatch f(ws, zeros(T, 3), 2, v, 2, 2, 2)
        @test_throws DimensionMismatch f(ws, v, 2, zeros(T, 3), 2, 2, 2)
        @test_throws ArgumentError f(ws, v, 2, v, 2, 2, 2; threads=3)
    end
    # A workspace size that would overflow is an error, not an under-allocation.
    @test_throws OverflowError JB.Workspace(T, 2^51)
    # Workspace with max_threads < 1 is clamped to 1.
    @test JB.Workspace(T, 0).max_threads == 1
    @test JB.Workspace(BigFloat, 0).max_threads == 1
end

# A minimal offset-indexed vector (indices 0:n-1) without OffsetArrays.
struct ZeroBased{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(z::ZeroBased) = size(z.data)
Base.axes(z::ZeroBased) = (0:(length(z.data) - 1),)
Base.getindex(z::ZeroBased, i::Int) = z.data[i + 1]
Base.setindex!(z::ZeroBased, v, i::Int) = (z.data[i + 1] = v)

@testset "Non-1-based buffers are rejected" begin
    for T in (Float64, BigFloat)
        ws = JB.Workspace(T, 1)
        v = zeros(T, 4)
        z = ZeroBased(zeros(T, 4))
        @test_throws ArgumentError JB.gemm_nn!(ws, z, 2, v, 2, v, 2, 2, 2, 2)
        @test_throws ArgumentError JB.gemm_nt!(ws, v, 2, z, 2, v, 2, 2, 2, 2)
        @test_throws ArgumentError JB.syrk_lower!(ws, z, 2, v, 2, 2, 2)
        @test_throws ArgumentError JB.trsm_lower!(ws, v, 2, z, 2, 2, 2)
        @test_throws ArgumentError JB.trsm_upper!(ws, z, 2, v, 2, 2, 2)
    end
end

# A DenseVector that is not host memory as far as the kernels know (stands in
# for e.g. a GPU array): it must take the generic path, never `pointer`.
struct OpaqueDense{T} <: DenseVector{T}
    data::Vector{T}
end
Base.size(z::OpaqueDense) = size(z.data)
Base.getindex(z::OpaqueDense, i::Int) = z.data[i]
Base.setindex!(z::OpaqueDense, v, i::Int) = (z.data[i] = v)
Base.pointer(::OpaqueDense) = error("SIMD path must not take a pointer to OpaqueDense")

@testset "Path parity and safety" begin
    for T in (Float64, Float32)
        ws = JB.Workspace(T, 4)
        # TRSM divides by the diagonal: a subnormal diagonal must not overflow
        # through 1/d on the SIMD path (or the generic path).
        d = T === Float64 ? 1e-309 : 1.0f-39
        x0 = T === Float64 ? 1e-300 : 1.0f-30
        for f in (JB.trsm_lower!, JB.trsm_upper!)
            X = [x0]
            f(ws, [d], 1, X, 1, 1, 1)
            @test isfinite(X[1]) && isapprox(X[1], x0 / d; rtol=10eps(T))
            Xs = maybe_strided([x0], true)
            f(ws, maybe_strided([d], true), 1, Xs, 1, 1, 1)
            @test isequal(collect(Xs), X)
        end
        # alpha scales A before the dot product on every path, so overflow
        # and Inf/NaN agree between the SIMD and generic paths.
        for (alpha, A, B) in ((T(Inf), T[1, 0], T[1, 1]), (floatmax(T), T[4, 1], T[1, 1]))
            C1 = zeros(T, 1)
            C2 = maybe_strided(zeros(T, 1), true)
            JB.gemm_nn!(ws, C1, 1, A, 2, B, 1, 1, 1, 2, alpha, zero(T))
            JB.gemm_nn!(
                ws,
                C2,
                1,
                maybe_strided(A, true),
                2,
                maybe_strided(B, true),
                1,
                1,
                1,
                2,
                alpha,
                zero(T),
            )
            @test isequal(C1, collect(C2))
            S1 = zeros(T, 1)
            S2 = maybe_strided(zeros(T, 1), true)
            JB.syrk_lower!(ws, S1, 1, A, 2, 1, 2, alpha, zero(T))
            JB.syrk_lower!(ws, S2, 1, maybe_strided(A, true), 2, 1, 2, alpha, zero(T))
            @test isequal(S1, collect(S2))
        end
        # Non-host DenseVectors take the generic path and stay correct.
        m, n, k = 5, 4, 3
        A = covdata(T, m * k, 1)
        B = covdata(T, k * n, 2)
        Cref = zeros(Float64, m * n)
        ref_gemm!(Cref, n, Float64.(A), k, Float64.(B), n, m, n, k, 1.0, 0)
        C = OpaqueDense(zeros(T, m * n))
        JB.gemm_nn!(ws, C, n, OpaqueDense(A), k, B, n, m, n, k; threads=4)
        @test close_enough(C.data, Cref, T)
    end
    # Packed outputs are never written from several tasks at once.
    @test !JB._threadsafe_writes(falses(8))
    @test JB._threadsafe_writes(zeros(8)) && JB._threadsafe_writes(view(zeros(8), 1:2:8))
end

@testset "Workspace invariants" begin
    ws = JB.Workspace(Float64, 2)
    @test !ismutable(ws)                     # max_threads can't be changed later
    @test_throws ArgumentError JB.Workspace{Float64}(Float64[], Float64[], 4)
    @test_throws ArgumentError JB.Workspace{Float64}(ws.a, ws.b, 3)   # A too small
    @test_throws ArgumentError JB.Workspace{Float64}(ws.a, Float64[], 1)
    @test_throws ArgumentError JB.Workspace{Float64}(ws.a, ws.b, 0)
    @test JB.Workspace{Float64}(ws.a, ws.b, 2).max_threads == 2
    @test JB.Workspace{BigFloat}(BigFloat[], BigFloat[], 8).max_threads == 8
    # A and B must not alias (packing A would clobber packed B).
    big = zeros(Float64, max(length(ws.a), length(ws.b)) + 8)
    @test_throws ArgumentError JB.Workspace{Float64}(big, big, 1)
    # Buffers resized after construction are caught before any packing.
    ws2 = JB.Workspace(Float64, 1)
    resize!(ws2.a, 1)
    v = zeros(4)
    @test_throws ArgumentError JB.gemm_nn!(ws2, v, 2, v, 2, v, 2, 2, 2, 2)
    @test_throws ArgumentError JB.syrk_lower!(ws2, v, 2, v, 2, 2, 2)
    @test_throws ArgumentError JB.trsm_lower!(ws2, v, 2, v, 2, 2, 2)
end
