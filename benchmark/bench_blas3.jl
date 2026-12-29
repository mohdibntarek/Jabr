# Dependency-free benchmark harness (standard-library OpenBLAS reference).
#
# Runs native Julia BLAS-3 kernels and the native Zig benchmark binary at
# 1 and 4 threads, and compares both against OpenBLAS (via Julia's
# standard-library LinearAlgebra). No external Julia packages are required.
#
# Usage:
#   julia --project=. benchmark/bench_blas3.jl            # quick sizes
#   julia --project=. benchmark/bench_blas3.jl --full     # large GEMM sizes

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
Threads.nthreads() >= maximum(THREADS) ||
    error("benchmark needs $(maximum(THREADS)) Julia threads, have $(Threads.nthreads()); run with julia -t$(maximum(THREADS))")
const TYPES = (Float64, Float32, ComplexF64, ComplexF32)

# ---------------------------------------------------------------------------
# Deterministic inputs
# ---------------------------------------------------------------------------

function fill_data!(x::Vector{T}, seed::Int) where {T}
    for i in eachindex(x)
        re = sin(1.7 * i + 3.1 * seed) + 0.25 * cos(0.9 * i - 0.7 * seed)
        im = 0.5 * sin(1.1 * i + 0.4 * seed)
        x[i] = T <: Complex ? T(re, im) : T(re)
    end
    return x
end

rand_vec(::Type{T}, len, seed) where {T} = fill_data!(Vector{T}(undef, len), seed)

function fill_structured!(::Type{T}, a::Vector{T}, n::Int, lower::Bool, seed::Int) where {T}
    fill_data!(a, seed)
    for i in 0:(n - 1)
        a[i * n + i + 1] = T <: Complex ? T(4 * n, 0.3) : T(4 * n)
        for j in 0:(n - 1)
            if (lower && i < j) || (!lower && i > j)
                a[i * n + j + 1] = zero(T)
            end
        end
    end
    return a
end

fill_lower!(a::Vector{T}, n::Int, seed::Int) where {T} = fill_structured!(T, a, n, true, seed)
fill_upper!(a::Vector{T}, n::Int, seed::Int) where {T} = fill_structured!(T, a, n, false, seed)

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

function min_time_pair(f_low, f_sug; reps::Int)
    f_low(); f_sug()
    b_low = Inf; b_sug = Inf
    for r in 1:reps
        if isodd(r)
            t0 = time_ns(); f_low(); dt = (time_ns() - t0) / 1e6; b_low = min(b_low, dt)
            t0 = time_ns(); f_sug(); dt = (time_ns() - t0) / 1e6; b_sug = min(b_sug, dt)
        else
            t0 = time_ns(); f_sug(); dt = (time_ns() - t0) / 1e6; b_sug = min(b_sug, dt)
            t0 = time_ns(); f_low(); dt = (time_ns() - t0) / 1e6; b_low = min(b_low, dt)
        end
    end
    return b_low, b_sug
end

function min_time_reset_pair(reset!, f_low, f_sug; reps::Int)
    reset!(); f_low()
    reset!(); f_sug()
    b_low = Inf; b_sug = Inf
    for r in 1:reps
        if isodd(r)
            reset!(); t0 = time_ns(); f_low(); dt = (time_ns() - t0) / 1e6; b_low = min(b_low, dt)
            reset!(); t0 = time_ns(); f_sug(); dt = (time_ns() - t0) / 1e6; b_sug = min(b_sug, dt)
        else
            reset!(); t0 = time_ns(); f_sug(); dt = (time_ns() - t0) / 1e6; b_sug = min(b_sug, dt)
            reset!(); t0 = time_ns(); f_low(); dt = (time_ns() - t0) / 1e6; b_low = min(b_low, dt)
        end
    end
    return b_low, b_sug
end

type_tag(::Type{Float64}) = "f64"
type_tag(::Type{Float32}) = "f32"
type_tag(::Type{ComplexF64}) = "c64"
type_tag(::Type{ComplexF32}) = "c32"

# ---------------------------------------------------------------------------
# Zig benchmark TSV
# ---------------------------------------------------------------------------

function run_zig_bench(full::Bool)
    zbin = get(ENV, "JABR_ZIG_BENCH", "")
    if isempty(zbin)
        zbin = joinpath(PKG_DIR, "native", "zig-out", "bin", "bench_blas3")
        if !isfile(zbin) && Sys.iswindows() && isfile(zbin * ".exe")
            zbin = zbin * ".exe"
        end
    end
    isfile(zbin) || error(
        "native Zig benchmark not found ($zbin); run `zig build bench` in native/ or set JABR_ZIG_BENCH",
    )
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

function gemm_sizes_for(::Type{T}, full::Bool) where {T}
    if full
        return T <: Complex ? (128, 256, 512, 1024) : (128, 256, 512, 1024, 2048)
    end
    return (128, 256, 512)
end

function run_julia_and_openblas(full::Bool)
    jres = Dict{Tuple{String,String,Int,Int,Int,Int},Tuple{Float64,Float64}}()
    ores = Dict{Tuple{String,String,Int,Int,Int,Int},Tuple{Float64,Float64}}()
    old_threads = BLAS.get_num_threads()
    try
        for T in TYPES
            tp = type_tag(T)
            jws = JB.Workspace(T, 4)
            oneT = one(T)
            zeroT = zero(T)
            # Real flops per multiply-add: a complex one costs 4x a real one.
            flopf = T <: Complex ? 4.0 : 1.0
            for th in THREADS
                BLAS.set_num_threads(th)

                # GEMM NN at all sizes, plus transposed/conjugate orientations.
                for n in gemm_sizes_for(T, full)
                    A = rand_vec(T, n * n, 1)
                    B = rand_vec(T, n * n, 2)
                    C = zeros(T, n * n)
                    work = flopf * 2.0 * n^3
                    reps = reps_for(work)
                    t_j = min_time(
                        () -> JB.gemm!(jws, C, n, A, n, B, n, n, n, n, oneT, zeroT;
                                       transa='N', transb='N', threads=th);
                        reps=reps,
                    )
                    jres[("gemm_nn", tp, th, n, n, n)] = (t_j, work / t_j / 1e6)
                    Ao = to_col(A, n, n); Bo = to_col(B, n, n); Co = zeros(T, n, n)
                    t_o = min_time(
                        () -> BLAS.gemm!('N', 'N', oneT, Ao, Bo, zeroT, Co);
                        reps=reps,
                    )
                    ores[("gemm_nn", tp, th, n, n, n)] = (t_o, work / t_o / 1e6)
                end

                nv = 512
                gemm_variants = (("gemm_nt", 'N', 'T'), ("gemm_tn", 'T', 'N'),
                                 ("gemm_tt", 'T', 'T'))
                if T <: Complex
                    gemm_variants = (gemm_variants..., ("gemm_nc", 'N', 'C'))
                end
                for (op, ta, tb) in gemm_variants
                    A = rand_vec(T, nv * nv, 1)
                    B = rand_vec(T, nv * nv, 2)
                    C = zeros(T, nv * nv)
                    work = flopf * 2.0 * nv^3
                    reps = reps_for(work)
                    t_j = min_time(
                        () -> JB.gemm!(jws, C, nv, A, nv, B, nv, nv, nv, nv, oneT, zeroT;
                                       transa=ta, transb=tb, threads=th);
                        reps=reps,
                    )
                    jres[(op, tp, th, nv, nv, nv)] = (t_j, work / t_j / 1e6)
                    Ao = to_col(A, nv, nv); Bo = to_col(B, nv, nv); Co = zeros(T, nv, nv)
                    t_o = min_time(
                        () -> BLAS.gemm!(ta, tb, oneT, Ao, Bo, zeroT, Co);
                        reps=reps,
                    )
                    ores[(op, tp, th, nv, nv, nv)] = (t_o, work / t_o / 1e6)
                end

                # Rank-k updates: SYRK / SYR2K and (complex) HERK / HER2K.
                for (n, k) in ((256, 128), (512, 256))
                    work = flopf * Float64(n^2 * k)
                    reps = reps_for(work)
                    for (op, uplo, tr) in (("syrk_lower", 'L', 'N'), ("syrk_upper", 'U', 'N'),
                                           ("syrk_lower_t", 'L', 'T'), ("syrk_upper_t", 'U', 'T'))
                        rows, cols = tr == 'N' ? (n, k) : (k, n)
                        A = rand_vec(T, rows * cols, 3)
                        C = zeros(T, n * n)
                        t_j = min_time(
                            () -> JB.syrk!(jws, C, n, A, cols, n, k, oneT, zeroT;
                                           uplo=uplo, trans=tr, threads=th);
                            reps=reps,
                        )
                        jres[(op, tp, th, n, n, k)] = (t_j, work / t_j / 1e6)
                        Ao = to_col(A, rows, cols); Co = zeros(T, n, n)
                        t_o = min_time(
                            () -> BLAS.syrk!(uplo, tr, oneT, Ao, zeroT, Co);
                            reps=reps,
                        )
                        ores[(op, tp, th, n, n, k)] = (t_o, work / t_o / 1e6)
                    end
                    for (op, uplo) in (("syr2k_lower", 'L'), ("syr2k_upper", 'U'))
                        A = rand_vec(T, n * k, 4)
                        B = rand_vec(T, n * k, 5)
                        C = zeros(T, n * n)
                        t_j = min_time(
                            () -> JB.syr2k!(jws, C, n, A, k, B, k, n, k, oneT, zeroT;
                                            uplo=uplo, trans='N', threads=th);
                            reps=reps,
                        )
                        jres[(op, tp, th, n, n, k)] = (t_j, 2work / t_j / 1e6)
                        Ao = to_col(A, n, k); Bo = to_col(B, n, k); Co = zeros(T, n, n)
                        t_o = min_time(
                            () -> BLAS.syr2k!(uplo, 'N', oneT, Ao, Bo, zeroT, Co);
                            reps=reps,
                        )
                        ores[(op, tp, th, n, n, k)] = (t_o, 2work / t_o / 1e6)
                    end
                    if T <: Complex
                        real_one = one(real(T)); real_zero = zero(real(T))
                        for (op, uplo, tr) in (("herk_lower", 'L', 'N'),
                                               ("herk_upper", 'U', 'N'),
                                               ("herk_lower_c", 'L', 'C'))
                            rows, cols = tr == 'N' ? (n, k) : (k, n)
                            A = rand_vec(T, rows * cols, 6)
                            C = zeros(T, n * n)
                            t_j = min_time(
                                () -> JB.herk!(jws, C, n, A, cols, n, k, real_one, real_zero;
                                               uplo=uplo, trans=tr, threads=th);
                                reps=reps,
                            )
                            jres[(op, tp, th, n, n, k)] = (t_j, work / t_j / 1e6)
                            Ao = to_col(A, rows, cols); Co = zeros(T, n, n)
                            t_o = min_time(
                                () -> BLAS.herk!(uplo, tr, real_one, Ao, real_zero, Co);
                                reps=reps,
                            )
                            ores[(op, tp, th, n, n, k)] = (t_o, work / t_o / 1e6)
                        end
                        for (op, uplo) in (("her2k_lower", 'L'), ("her2k_upper", 'U'))
                            A = rand_vec(T, n * k, 7)
                            B = rand_vec(T, n * k, 8)
                            C = zeros(T, n * n)
                            t_j = min_time(
                                () -> JB.her2k!(jws, C, n, A, k, B, k, n, k, oneT, real_zero;
                                                uplo=uplo, trans='N', threads=th);
                                reps=reps,
                            )
                            jres[(op, tp, th, n, n, k)] = (t_j, 2work / t_j / 1e6)
                            Ao = to_col(A, n, k); Bo = to_col(B, n, k); Co = zeros(T, n, n)
                            t_o = min_time(
                                () -> BLAS.her2k!(uplo, 'N', oneT, Ao, Bo, real_zero, Co);
                                reps=reps,
                            )
                            ores[(op, tp, th, n, n, k)] = (t_o, 2work / t_o / 1e6)
                        end
                    end
                end

                # SYMM / HEMM at 512.
                ns = 512
                symm_ops = (("symm_left_lower", false, 'L', 'L'),
                            ("symm_right_upper", false, 'R', 'U'))
                if T <: Complex
                    symm_ops = (symm_ops...,
                                ("hemm_left_lower", true, 'L', 'L'),
                                ("hemm_right_upper", true, 'R', 'U'))
                end
                for (op, herm, side, uplo) in symm_ops
                    A = uplo == 'L' ? fill_lower!(rand_vec(T, ns * ns, 9), ns, 9) :
                        fill_upper!(rand_vec(T, ns * ns, 9), ns, 9)
                    B = rand_vec(T, ns * ns, 10)
                    C = zeros(T, ns * ns)
                    work = flopf * 2.0 * ns^3
                    reps = reps_for(work)
                    f_j = herm ? JB.hemm! : JB.symm!
                    t_j = min_time(
                        () -> f_j(jws, C, ns, A, ns, B, ns, ns, ns, oneT, zeroT;
                                  side=side, uplo=uplo, threads=th);
                        reps=reps,
                    )
                    jres[(op, tp, th, ns, ns, ns)] = (t_j, work / t_j / 1e6)
                    Ao = to_col(A, ns, ns); Bo = to_col(B, ns, ns); Co = zeros(T, ns, ns)
                    f_o = herm ? BLAS.hemm! : BLAS.symm!
                    t_o = min_time(
                        () -> f_o(side, uplo, oneT, Ao, Bo, zeroT, Co);
                        reps=reps,
                    )
                    ores[(op, tp, th, ns, ns, ns)] = (t_o, work / t_o / 1e6)
                end

                # TRMM / TRSM at 512 x 64.
                nt = 512
                nrhs = 64
                # Left-sided triangular ops.
                for (op, uplo, tr, unit, trmm) in (
                    ("trmm_left_lower", 'L', 'N', 'N', true),
                    ("trmm_left_upper", 'U', 'N', 'N', true),
                    ("trsm_lower", 'L', 'N', 'N', false),
                    ("trsm_upper", 'U', 'N', 'N', false),
                    ("trsm_lower_t", 'L', 'T', 'N', false),
                    ("trsm_lower_unit", 'L', 'N', 'U', false),
                )
                    A = uplo == 'L' ? fill_lower!(rand_vec(T, nt * nt, 11), nt, 11) :
                        fill_upper!(rand_vec(T, nt * nt, 11), nt, 11)
                    X0 = rand_vec(T, nt * nrhs, 12)
                    X = copy(X0)
                    work = flopf * Float64(nt * nt * nrhs)
                    reps = reps_for(work)
                    if trmm
                        t_j = min_time_reset(
                            () -> copyto!(X, X0),
                            () -> JB.trmm!(jws, A, nt, X, nrhs, nt, nrhs, oneT;
                                           side='L', uplo=uplo, transa=tr, diag=unit, threads=th);
                            reps=reps,
                        )
                    else
                        t_j = min_time_reset(
                            () -> copyto!(X, X0),
                            () -> JB.trsm!(jws, A, nt, X, nrhs, nt, nrhs, oneT;
                                           side='L', uplo=uplo, transa=tr, diag=unit, threads=th);
                            reps=reps,
                        )
                    end
                    jres[(op, tp, th, nt, nt, nrhs)] = (t_j, work / t_j / 1e6)
                    Ao = to_col(A, nt, nt); Xo0 = to_col(X0, nt, nrhs); Xo = copy(Xo0)
                    f_o = if trmm
                        () -> BLAS.trmm!('L', uplo, tr, unit, oneT, Ao, Xo)
                    else
                        () -> BLAS.trsm!('L', uplo, tr, unit, oneT, Ao, Xo)
                    end
                    t_o = min_time_reset(() -> copyto!(Xo, Xo0), f_o; reps=reps)
                    ores[(op, tp, th, nt, nt, nrhs)] = (t_o, work / t_o / 1e6)
                end
                # Right-sided TRSM with B = 512 x 64, A = 64 x 64.
                for (op, uplo) in (("trsm_right_lower", 'L'), ("trsm_right_upper", 'U'))
                    A = uplo == 'L' ? fill_lower!(rand_vec(T, nrhs * nrhs, 13), nrhs, 13) :
                        fill_upper!(rand_vec(T, nrhs * nrhs, 13), nrhs, 13)
                    X0 = rand_vec(T, nt * nrhs, 14)
                    X = copy(X0)
                    work = flopf * Float64(nt * nrhs * nrhs)
                    reps = reps_for(work)
                    t_j = min_time_reset(
                        () -> copyto!(X, X0),
                        () -> JB.trsm!(jws, A, nrhs, X, nrhs, nt, nrhs, oneT;
                                       side='R', uplo=uplo, transa='N', diag='N', threads=th);
                        reps=reps,
                    )
                    jres[(op, tp, th, nt, nrhs, nrhs)] = (t_j, work / t_j / 1e6)
                    Ao = to_col(A, nrhs, nrhs); Xo0 = to_col(X0, nt, nrhs); Xo = copy(Xo0)
                    t_o = min_time_reset(
                        () -> copyto!(Xo, Xo0),
                        () -> BLAS.trsm!('R', uplo, 'N', 'N', oneT, Ao, Xo);
                        reps=reps,
                    )
                    ores[(op, tp, th, nt, nrhs, nrhs)] = (t_o, work / t_o / 1e6)
                end
            end
        end
    finally
        BLAS.set_num_threads(old_threads)
    end
    return jres, ores
end

# ---------------------------------------------------------------------------
# Sugar API overhead (same kernel geometry as the low-level benchmark)
# ---------------------------------------------------------------------------

function run_julia_sugar_overhead(full::Bool)
    res = Dict{Tuple{String,String,Int,Int,Int,Int},Tuple{Float64,Float64}}()
    for T in TYPES
        tp = type_tag(T)
        jws = JB.Workspace(T, 4)
        oneT = one(T)
        zeroT = zero(T)
        for th in THREADS
            # GEMM NN: sugar on column-major matrices maps to C^T = B^T A^T
            # (same N/N low-level call on the swapped buffers for square shapes).
            for n in gemm_sizes_for(T, full)
                av = rand_vec(T, n * n, 1); bv = rand_vec(T, n * n, 2); cv = zeros(T, n * n)
                Am = reshape(av, n, n); Bm = reshape(bv, n, n); Cm = reshape(cv, n, n)
                work = 2.0 * n^3; reps = max(reps_for(work), 25)
                t_low, t_sug = min_time_pair(
                    () -> JB.gemm!(jws, cv, n, bv, n, av, n, n, n, n, oneT, zeroT;
                                   transa='N', transb='N', threads=th),
                    () -> gemm!(Cm, Am, Bm, oneT, zeroT; threads=th);
                    reps=reps,
                )
                res[("gemm_nn", tp, th, n, n, n)] = (t_low, t_sug)
            end
            # GEMM NT at 512: C = A * transpose(P).
            let n = 512
                av = rand_vec(T, n * n, 1); pv = rand_vec(T, n * n, 2); cv = zeros(T, n * n)
                Am = reshape(av, n, n); P = reshape(pv, n, n); Cm = reshape(cv, n, n)
                work = 2.0 * n^3; reps = max(reps_for(work), 25)
                t_low, t_sug = min_time_pair(
                    () -> JB.gemm!(jws, cv, n, pv, n, av, n, n, n, n, oneT, zeroT;
                                   transa='T', transb='N', threads=th),
                    () -> gemm!(Cm, Am, transpose(P), oneT, zeroT; threads=th);
                    reps=reps,
                )
                res[("gemm_nt", tp, th, n, n, n)] = (t_low, t_sug)
            end
            # SYRK lower/upper, normal/transposed.
            for (n, k) in ((256, 128), (512, 256))
                work = Float64(n^2 * k); reps = max(reps_for(work), 25)
                for (op, uplo, tr) in (("syrk_lower", :L, :N), ("syrk_upper", :U, :N),
                                       ("syrk_lower_t", :L, :T), ("syrk_upper_t", :U, :T))
                    rows, cols = tr === :N ? (n, k) : (k, n)
                    av = rand_vec(T, rows * cols, 3); cv = zeros(T, n * n)
                    Am = reshape(av, rows, cols); Cm = reshape(cv, n, n)
                    low_uplo = uplo === :L ? 'U' : 'L'
                    low_tr = tr === :N ? 'T' : 'N'
                    t_low, t_sug = min_time_pair(
                        () -> JB.syrk!(jws, cv, n, av, rows, n, k, oneT, zeroT;
                                       uplo=low_uplo, trans=low_tr, threads=th),
                        () -> syrk!(Cm, Am, oneT, zeroT; uplo=uplo, trans=tr, threads=th);
                        reps=reps,
                    )
                    res[(op, tp, th, n, n, k)] = (t_low, t_sug)
                end
            end
            # TRSM left/right at 512 x 64.
            let nt = 512, nrhs = 64
                for (op, side, uplo, tr, diag) in (
                    ("trsm_lower", :L, :L, 'N', 'N'),
                    ("trsm_upper", :L, :U, 'N', 'N'),
                    ("trsm_lower_t", :L, :L, 'T', 'N'),
                    ("trsm_lower_unit", :L, :L, 'N', 'U'),
                    ("trsm_right_lower", :R, :L, 'N', 'N'),
                    ("trsm_right_upper", :R, :U, 'N', 'N'),
                )
                    ad = side === :L ? nt : nrhs
                    av = uplo === :L ? fill_lower!(rand_vec(T, ad * ad, 11), ad, 11) :
                        fill_upper!(rand_vec(T, ad * ad, 11), ad, 11)
                    xv0 = rand_vec(T, nt * nrhs, 12); xv = copy(xv0)
                    work = Float64(nt * nrhs * (side === :L ? nt : nrhs))
                    reps = max(reps_for(work), 25)
                    Am = reshape(av, ad, ad); Xm = reshape(xv, nt, nrhs)
                    low_side = side === :L ? 'R' : 'L'
                    low_uplo = uplo === :L ? 'U' : 'L'
                    t_low, t_sug = min_time_reset_pair(
                        () -> copyto!(xv, xv0),
                        () -> JB.trsm!(jws, av, ad, xv, nt, nrhs, nt, oneT;
                                       side=low_side, uplo=low_uplo, transa=tr,
                                       diag=diag, threads=th),
                        () -> trsm!(Am, Xm, oneT; side=side, uplo=uplo, transa=tr,
                                    diag=diag, threads=th);
                        reps=reps,
                    )
                    key = side === :L ? (op, tp, th, nt, nt, nrhs) :
                        (op, tp, th, nt, nrhs, nrhs)
                    res[key] = (t_low, t_sug)
                end
            end
        end
    end
    return res
end

function emit_sugar_overhead(jover, zres)
    println("### Sugar API overhead\n")
    println("Low-level equivalent vs sugar API at the benchmarked sizes (ratio is sugar/low-level; values near 1.00x mean no measurable overhead).\n")
    println("| Kernel | Size | Type | Threads | Julia low ms | Julia sugar ms | Julia ratio | Zig low ms | Zig sugar ms | Zig ratio |")
    println("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for th in THREADS, T in TYPES
        tp = type_tag(T)
        rowkeys = sort([k for k in Base.keys(jover) if k[2] == tp && k[3] == th],
                       by = k -> (k[1], k[4], k[5], k[6]))
        for key in rowkeys
            op, m, n, k = key[1], key[4], key[5], key[6]
            sz = size_label(op, m, n, k)
            jl, js = jover[key]
            zl_key = (op, tp, th, m, n, k)
            zs_key = ("sugar_" * op, tp, th, m, n, k)
            if haskey(zres, zl_key) && haskey(zres, zs_key)
                zl = zres[zl_key][1]; zs = zres[zs_key][1]
                @printf("| %s | %s | %s | %d | %.3f | %.3f | %.2fx | %.3f | %.3f | %.2fx |\n",
                        op, sz, T, th, jl, js, js / jl, zl, zs, zs / zl)
            else
                @printf("| %s | %s | %s | %d | %.3f | %.3f | %.2fx | - | - | - |\n",
                        op, sz, T, th, jl, js, js / jl)
            end
        end
    end
    println()
    return nothing
end

# ---------------------------------------------------------------------------
# Combined table
# ---------------------------------------------------------------------------

function size_label(op, m, n, k)
    if startswith(op, "gemm_") || startswith(op, "symm_") || startswith(op, "hemm_")
        return "$(m)³"
    elseif startswith(op, "syrk_") || startswith(op, "syr2k_") ||
           startswith(op, "herk_") || startswith(op, "her2k_")
        return "$(m)×$(k)"
    else
        return "$(m)×$(k)"
    end
end

function emit_row(key, sz, jres, zres, ores)
    jms, jgf = jres[key]
    haskey(zres, key) || error("Zig benchmark produced no row for $key")
    zms, zgf = zres[key]
    oms, ogf = ores[key]
    @printf("| %s | %s | %.3f | %.3f | %.3f | %.1f | %.1f | %.1f | %.2fx | %.2fx |\n",
            key[1], sz, jms, zms, oms, jgf, zgf, ogf, jms / oms, zms / oms)
end

function main()
    zres = run_zig_bench(full)
    jres, ores = run_julia_and_openblas(full)
    jover = run_julia_sugar_overhead(full)
    for th in THREADS, T in TYPES
        tp = type_tag(T)
        println("### ", th, " thread ", T, "\n")
        println("| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |")
        println("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        rowkeys = sort!(collect(Iterators.filter(k -> k[2] == tp && k[3] == th, keys(jres))),
                        by = k -> (k[1], k[4], k[5], k[6]))
        for key in rowkeys
            emit_row(key, size_label(key[1], key[4], key[5], key[6]), jres, zres, ores)
        end
        println()
    end
    emit_sugar_overhead(jover, zres)
    return nothing
end

main()
