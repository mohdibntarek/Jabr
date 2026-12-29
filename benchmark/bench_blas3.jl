# Dependency-free benchmark harness (standard-library OpenBLAS reference).
#
# Runs native Julia BLAS-3 kernels and the native Zig benchmark binary at
# 1 and 4 threads, and compares both against OpenBLAS (via Julia's
# standard-library LinearAlgebra). No external Julia packages are required.
#
# Usage:
#   julia --project=. benchmark/bench_blas3.jl            # quick sizes
#   julia --project=. benchmark/bench_blas3.jl --full     # 1024/2048 sizes

using Jabr
using LinearAlgebra
using Printf

const JB = Jabr.JuliaBlas3
const PKG_DIR = normpath(joinpath(@__DIR__, ".."))

function ensure_threads()
    Threads.nthreads() >= 4 && return
    get(ENV, "JABR_BENCH_CHILD", "0") == "1" && return
    julia = Base.julia_cmd()
    proj = dirname(Base.active_project())
    cmd = `$julia --startup-file=no --project=$proj $(@__FILE__) $(ARGS)`
    cmd = addenv(cmd, "JULIA_NUM_THREADS" => "4", "JABR_BENCH_CHILD" => "1")
    run(cmd)
    exit()
end

ensure_threads()
full = "--full" in ARGS
THREADS = (1, 4)
# The '4 thread' rows must really run on 4 Julia threads (JABR_BENCH_CHILD may
# be inherited from the environment and skip the relaunch).
Threads.nthreads() >= maximum(THREADS) ||
    error("benchmark needs $(maximum(THREADS)) Julia threads, have $(Threads.nthreads()); run with julia -t$(maximum(THREADS))")
types = (Float64, Float32)

# ---------------------------------------------------------------------------
# Deterministic inputs
# ---------------------------------------------------------------------------

function fill_data!(x::Vector{T}, seed::Int) where {T}
    for i in eachindex(x)
        x[i] = T(sin(1.7 * i + 3.1 * seed) + 0.25 * cos(0.9 * i - 0.7 * seed))
    end
    return x
end

rand_vec(::Type{T}, len, seed) where {T} = fill_data!(Vector{T}(undef, len), seed)

function fill_lower!(a::Vector{T}, n::Int, seed::Int) where {T}
    fill_data!(a, seed)
    for i in 0:(n - 1)
        a[i * n + i + 1] += T(4 * n)
        for j in (i + 1):(n - 1)
            a[i * n + j + 1] = zero(T)
        end
    end
    return a
end

function fill_upper!(a::Vector{T}, n::Int, seed::Int) where {T}
    fill_data!(a, seed)
    for i in 0:(n - 1)
        a[i * n + i + 1] += T(4 * n)
        for j in 0:(i - 1)
            a[i * n + j + 1] = zero(T)
        end
    end
    return a
end

# Logical row-major matrix -> column-major Matrix for OpenBLAS.
function to_col(V::Vector{T}, m::Int, n::Int) where {T}
    M = Matrix{T}(undef, m, n)
    @inbounds for j in 1:n, i in 1:m
        M[i, j] = V[(i - 1) * n + j]
    end
    return M
end

function reps_for(work::Float64)
    work >= 2e9 && return 3
    work >= 2e8 && return 7
    return 15
end

function min_time(f; reps::Int)
    f()
    best = Inf
    for _ in 1:reps
        t0 = time_ns()
        f()
        dt = (time_ns() - t0) / 1e6
        best = min(best, dt)
    end
    return best
end

function min_time_reset(reset!, f; reps::Int)
    reset!()
    f()
    best = Inf
    for _ in 1:reps
        reset!()
        t0 = time_ns()
        f()
        dt = (time_ns() - t0) / 1e6
        best = min(best, dt)
    end
    return best
end

type_tag(::Type{Float64}) = "f64"
type_tag(::Type{Float32}) = "f32"

# ---------------------------------------------------------------------------
# Zig benchmark TSV
# ---------------------------------------------------------------------------

function run_zig_bench(full::Bool)
    zbin = get(ENV, "JABR_ZIG_BENCH", "")
    if isempty(zbin)
        zbin = joinpath(PKG_DIR, "native", "zig-out", "bin", "bench_blas3")
    end
    isfile(zbin) || error(
        "native Zig benchmark not found ($zbin); run `zig build bench` in native/ or set JABR_ZIG_BENCH",
    )
    # Request exactly the thread counts this harness tabulates.
    thr = "--threads=" * join(THREADS, ',')
    cmd = full ? `$zbin --full $thr` : `$zbin $thr`
    out = read(cmd, String)
    res = Dict{Tuple{String,String,Int,Int,Int,Int},Tuple{Float64,Float64}}()
    for line in split(chomp(out), '\n')
        isempty(line) && continue
        startswith(line, "op\t") && continue
        parts = split(line, '\t')
        length(parts) == 9 || error("malformed Zig benchmark line: $(repr(line))")
        op = String(parts[1])
        tp = String(parts[2])
        th = parse(Int, parts[3])
        m = parse(Int, parts[4])
        n = parse(Int, parts[5])
        k = parse(Int, parts[6])
        ms = parse(Float64, parts[8])
        gflops = parse(Float64, parts[9])
        res[(op, tp, th, m, n, k)] = (ms, gflops)
    end
    return res
end

# ---------------------------------------------------------------------------
# Julia native + OpenBLAS timing
# ---------------------------------------------------------------------------

function run_julia_and_openblas(full::Bool)
    jres = Dict{Tuple{String,String,Int,Int,Int,Int},Tuple{Float64,Float64}}()
    ores = Dict{Tuple{String,String,Int,Int,Int,Int},Tuple{Float64,Float64}}()
    old_threads = BLAS.get_num_threads()
    try
        for T in types
            tp = type_tag(T)
            jws = JB.Workspace(T, 4)
            for th in THREADS
                BLAS.set_num_threads(th)

                gemm_sizes = full ? (128, 256, 512, 1024, 2048) : (128, 256, 512)
                for n in gemm_sizes
                    A = rand_vec(T, n * n, 1)
                    B = rand_vec(T, n * n, 2)
                    C = zeros(T, n * n)
                    work = 2.0 * n^3
                    reps = reps_for(work)
                    t_j = min_time(
                        () -> JB.gemm_nn!(jws, C, n, A, n, B, n, n, n, n, T(1), T(0); threads=th);
                        reps=reps,
                    )
                    jres[("gemm_nn", tp, th, n, n, n)] = (t_j, work / t_j / 1e6)

                    Ao = to_col(A, n, n); Bo = to_col(B, n, n); Co = zeros(T, n, n)
                    t_o = min_time(
                        () -> BLAS.gemm!('N', 'N', T(1), Ao, Bo, T(0), Co);
                        reps=reps,
                    )
                    ores[("gemm_nn", tp, th, n, n, n)] = (t_o, work / t_o / 1e6)
                end

                for (n, k) in ((256, 128), (512, 256))
                    A = rand_vec(T, n * k, 3)
                    C = zeros(T, n * n)
                    work = Float64(n^2 * k)
                    reps = reps_for(work)
                    t_j = min_time(
                        () -> JB.syrk_lower!(jws, C, n, A, k, n, k, T(1), T(0); threads=th);
                        reps=reps,
                    )
                    jres[("syrk_lower", tp, th, n, n, k)] = (t_j, work / t_j / 1e6)

                    Ao = to_col(A, n, k); Co = zeros(T, n, n)
                    t_o = min_time(
                        () -> BLAS.syrk!('L', 'N', T(1), Ao, T(0), Co);
                        reps=reps,
                    )
                    ores[("syrk_lower", tp, th, n, n, k)] = (t_o, work / t_o / 1e6)
                end

                for op in ("trsm_lower", "trsm_upper")
                    n = 512
                    nrhs = 64
                    L = op == "trsm_lower" ? fill_lower!(rand_vec(T, n * n, 4), n, 4) :
                        fill_upper!(rand_vec(T, n * n, 4), n, 4)
                    X0 = rand_vec(T, n * nrhs, 5)
                    X = copy(X0)
                    work = Float64(n^2 * nrhs)
                    reps = reps_for(work)
                    f_j = if op == "trsm_lower"
                        () -> JB.trsm_lower!(jws, L, n, X, nrhs, n, nrhs, T(1); threads=th)
                    else
                        () -> JB.trsm_upper!(jws, L, n, X, nrhs, n, nrhs, T(1); threads=th)
                    end
                    t_j = min_time_reset(() -> copyto!(X, X0), f_j; reps=reps)
                    jres[(op, tp, th, n, n, nrhs)] = (t_j, work / t_j / 1e6)

                    Lo = to_col(L, n, n); Xo0 = to_col(X0, n, nrhs); Xo = copy(Xo0)
                    f_o = if op == "trsm_lower"
                        () -> BLAS.trsm!('L', 'L', 'N', 'N', T(1), Lo, Xo)
                    else
                        () -> BLAS.trsm!('L', 'U', 'N', 'N', T(1), Lo, Xo)
                    end
                    t_o = min_time_reset(() -> copyto!(Xo, Xo0), f_o; reps=reps)
                    ores[(op, tp, th, n, n, nrhs)] = (t_o, work / t_o / 1e6)
                end

            end
        end
    finally
        BLAS.set_num_threads(old_threads)
    end
    return jres, ores
end

# ---------------------------------------------------------------------------
# Combined table
# ---------------------------------------------------------------------------

function size_label(op, m, n, k)
    # TRSM keys carry (n, n, nrhs); show the n×nrhs right-hand side.
    (op == "trsm_lower" || op == "trsm_upper") && return "$m×$k"
    op == "syrk_lower" && return "$m×$k"
    return string(m, "³")
end

function main()
    zres = run_zig_bench(full)
    jres, ores = run_julia_and_openblas(full)
    # One section per (threads, type), in the `### N thread FloatXX` format that
    # docs/benchmarking.md and the scripts/build_docs.jl selectors expect.
    # Ratio columns are time ratios: values above 1 mean slower than OpenBLAS.
    for th in THREADS, T in types
        tp = type_tag(T)
        println("### ", th, " thread ", T, "\n")
        println("| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |")
        println("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        begin
            gemm_sizes = full ? (128, 256, 512, 1024, 2048) : (128, 256, 512)
            for n in gemm_sizes
                key = ("gemm_nn", tp, th, n, n, n)
                emit_row(key, size_label("gemm_nn", n, n, n), jres, zres, ores)
            end
            for (n, k) in ((256, 128), (512, 256))
                key = ("syrk_lower", tp, th, n, n, k)
                emit_row(key, size_label("syrk_lower", n, n, k), jres, zres, ores)
            end
            for op in ("trsm_lower", "trsm_upper")
                key = (op, tp, th, 512, 512, 64)
                emit_row(key, size_label(op, 512, 512, 64), jres, zres, ores)
            end
        end
        println()
    end
    return nothing
end

function emit_row(key, sz, jres, zres, ores)
    jms, jgf = jres[key]
    # A missing Zig row is always an error, so the CI smoke test catches a
    # broken bench (JABR_ZIG_BENCH must point at a compatible binary).
    haskey(zres, key) || error("Zig benchmark produced no row for $key")
    zms, zgf = zres[key]
    oms, ogf = ores[key]
    @printf("| %s | %s | %.3f | %.3f | %.3f | %.1f | %.1f | %.1f | %.2fx | %.2fx |\n",
            key[1], sz, jms, zms, oms, jgf, zgf, ogf, jms / oms, zms / oms)
end

main()
