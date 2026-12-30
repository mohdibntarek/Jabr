# Dependency-free benchmark harness (standard-library OpenBLAS reference).
#
# Runs native Julia BLAS-3 kernels, the native Zig benchmark binary, and
# OpenBLAS (via Julia's standard-library LinearAlgebra) at 1/4/8 threads by
# default (or `--threads=1,4`). No external Julia packages are required.
#
# Timing methodology:
#   * every candidate runs in its own worker process (the Julia kernels, Zig
#     binary, and OpenBLAS never share a process); this prevents one library's
#     spinning worker pool from stealing cores from another candidate;
#   * optional P-core pinning with `--pin` (or JABR_BENCH_PIN=1) is inherited
#     by every worker (`taskset -c 0-15` on Linux, process affinity on Windows);
#   * paired rounds run all candidates and alternate their execution order;
#     thread counts are visited in ascending/descending order across types;
#   * each worker warms up once, records 5/9/15 per-repetition samples per row
#     depending on size, and the parent pools samples across rounds;
#   * every row reports the minimum time; min / median / CV% dispersion is
#     reported for representative kernels at the end.
#
# Usage:
#   julia --project=. benchmark/bench_blas3.jl            # quick sizes
#   julia --project=. benchmark/bench_blas3.jl --full     # large GEMM sizes
#   julia --project=. benchmark/bench_blas3.jl --pin --threads=1,4,8 --rounds=2

using Jabr
using LinearAlgebra
using Printf

const JB = Jabr.JuliaBlas3
const PKG_DIR = normpath(joinpath(@__DIR__, ".."))

function parse_threads_arg(args)
    spec = "1,4,8"
    for a in args
        if startswith(a, "--threads=")
            spec = a[(length("--threads=") + 1):end]
        end
    end
    ts = Tuple(parse(Int, strip(x)) for x in split(spec, ',') if !isempty(strip(x)))
    isempty(ts) && error("no thread counts parsed from --threads=$(spec)")
    all(>(0), ts) || error("thread counts must be positive")
    return ts
end

function parse_rounds_arg(args)
    rounds = 2
    for a in args
        if startswith(a, "--rounds=")
            rounds = parse(Int, a[(length("--rounds=") + 1):end])
        end
    end
    rounds >= 1 || error("--rounds must be >= 1")
    return rounds
end

function parse_worker_arg(args)
    worker = nothing
    for a in args
        if startswith(a, "--worker=")
            worker = String(a[(length("--worker=") + 1):end])
        end
    end
    return worker
end

const PIN_CPU_LIST = Ref{String}("0-15")

# Select one logical CPU per physical performance core (no SMT siblings), so
# an 8-thread benchmark uses eight distinct P-cores rather than sharing cores
# across SMT threads.  Falls back to CPUs 0-15 if topology detection fails.
function detect_pin_cpus()
    if Sys.iswindows()
        try
            len = Ref{UInt32}(0)
            ccall(
                (:GetLogicalProcessorInformationEx, "kernel32"),
                stdcall,
                Cint,
                (Cint, Ptr{Cvoid}, Ptr{UInt32}),
                0,
                C_NULL,
                len,
            )
            len[] > 0 || return UInt64(0xFFFF)
            buf = Vector{UInt8}(undef, len[])
            ok = ccall(
                (:GetLogicalProcessorInformationEx, "kernel32"),
                stdcall,
                Cint,
                (Cint, Ptr{Cvoid}, Ptr{UInt32}),
                0,
                pointer(buf),
                len,
            )
            ok != 0 || return UInt64(0xFFFF)
            cores = Tuple{Int,Int}[]  # (efficiency class, logical cpu)
            off = 0
            while off + 8 <= length(buf)
                rel = unsafe_load(Ptr{UInt32}(pointer(buf, off + 1)))
                sz = unsafe_load(Ptr{UInt32}(pointer(buf, off + 5)))
                sz >= 8 || break
                if rel == 0
                    eff = Int(buf[off + 9])
                    gc = unsafe_load(Ptr{UInt16}(pointer(buf, off + 31)))
                    base = off + 33
                    for g in 0:(Int(gc) - 1)
                        gp = base + g * 16
                        gp + 16 <= length(buf) + 1 || break
                        mask = unsafe_load(Ptr{UInt64}(pointer(buf, gp)))
                        group = unsafe_load(Ptr{UInt16}(pointer(buf, gp + 8)))
                        group == 0 || continue
                        for bit in 0:63
                            if ((mask >> bit) & 1) != 0
                                push!(cores, (eff, bit))
                            end
                        end
                    end
                end
                off += Int(sz)
            end
            isempty(cores) && return UInt64(0xFFFF)
            maxeff = maximum(first, cores)
            pmask = UInt64(0)
            for (eff, cpu) in cores
                eff == maxeff && cpu < 64 && (pmask |= UInt64(1) << cpu)
            end
            return pmask == 0 ? UInt64(0xFFFF) : pmask
        catch
            return UInt64(0x5555)
        end
    elseif Sys.islinux()
        try
            groups = Dict{String,Vector{Tuple{Int,Int}}}()
            for name in readdir("/sys/devices/system/cpu")
                m = match(r"^cpu(\d+)$", name)
                m === nothing && continue
                cpu = parse(Int, m.captures[1])
                sibpath = "/sys/devices/system/cpu/$(name)/topology/thread_siblings_list"
                isfile(sibpath) || continue
                sib = strip(read(sibpath, String))
                freq = 0
                fpath = "/sys/devices/system/cpu/$(name)/cpufreq/cpuinfo_max_freq"
                isfile(fpath) &&
                    (freq = something(tryparse(Int, strip(read(fpath, String))), 0))
                push!(get!(groups, sib, Tuple{Int,Int}[]), (freq, cpu))
            end
            isempty(groups) && return UInt64(0)
            picks = Int[]
            for (_, g) in groups
                sort!(g; by=x -> -x[1])
                push!(picks, g[1][2])
            end
            sort!(picks)
            mask = UInt64(0)
            for cpu in picks
                cpu < 64 && (mask |= UInt64(1) << cpu)
            end
            return mask == 0 ? UInt64(0) : mask
        catch
            return UInt64(0)
        end
    end
    return UInt64(0)
end

function pin_to_performance_cores()
    if Sys.iswindows()
        pmask = detect_pin_cpus()
        pmask != 0 || (pmask = UInt64(0xFFFF))
        ok = ccall(
            (:SetProcessAffinityMask, "kernel32"),
            stdcall,
            Cint,
            (UInt, UInt),
            typemax(UInt),
            UInt(pmask),
        )
        if ok != 0
            cpus = String[]
            for bit in 0:63
                if ((pmask >> bit) & 1) != 0
                    push!(cpus, string(bit))
                end
            end
            PIN_CPU_LIST[] = join(cpus, ",")
        else
            @warn "SetProcessAffinityMask failed; continuing unpinned"
        end
    elseif Sys.islinux()
        try
            pmask = detect_pin_cpus()
            cpus = Int[]
            if pmask != 0
                for bit in 0:63
                    if ((pmask >> bit) & 1) != 0
                        push!(cpus, bit)
                    end
                end
            end
            isempty(cpus) && (cpus = collect(0:15))
            mask = zeros(UInt8, 128)
            for cpu in cpus
                if cpu < 128 * 8
                    mask[div(cpu, 8) + 1] |= UInt8(1) << (cpu % 8)
                end
            end
            rc = ccall(
                :sched_setaffinity,
                Cint,
                (Cint, Csize_t, Ptr{UInt8}),
                0,
                length(mask),
                pointer(mask),
            )
            if rc == 0
                PIN_CPU_LIST[] = join(cpus, ",")
            else
                @warn "sched_setaffinity failed; continuing unpinned"
            end
        catch err
            @warn "could not pin to performance cores" exception = err
        end
    else
        @warn "CPU pinning is not implemented on this platform; continuing unpinned"
    end
    return nothing
end

full = "--full" in ARGS
THREADS = parse_threads_arg(ARGS)
ROUNDS = parse_rounds_arg(ARGS)
WORKER = parse_worker_arg(ARGS)
PIN_CORES = ("--pin" in ARGS) || (get(ENV, "JABR_BENCH_PIN", "0") == "1")
const TYPES = (Float64, Float32, ComplexF64, ComplexF32)

# The parent only orchestrates worker processes; run it single-threaded so its
# idle Julia worker threads cannot steal cores from the measured candidate.
if WORKER === nothing && Threads.nthreads() > 1 && get(ENV, "JABR_BENCH_SINGLE", "0") != "1"
    julia = Base.julia_cmd()
    proj = dirname(Base.active_project())
    cmd = `$julia --startup-file=no --project=$proj $(@__FILE__) $(ARGS)`
    cmd = addenv(cmd, "JULIA_NUM_THREADS" => "1", "JABR_BENCH_SINGLE" => "1")
    run(cmd)
    exit()
end

function ensure_worker_threads(need::Int)
    Threads.nthreads() >= need && return nothing
    return error(
        "Julia worker needs $need threads, have $(Threads.nthreads()); run with julia -t$need",
    )
end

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

function fill_lower!(a::Vector{T}, n::Int, seed::Int) where {T}
    return fill_structured!(T, a, n, true, seed)
end
function fill_upper!(a::Vector{T}, n::Int, seed::Int) where {T}
    return fill_structured!(T, a, n, false, seed)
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
    work >= 2e9 && return 5
    work >= 2e8 && return 9
    return 15
end

type_tag(::Type{Float64}) = "f64"
type_tag(::Type{Float32}) = "f32"
type_tag(::Type{ComplexF64}) = "c64"
type_tag(::Type{ComplexF32}) = "c32"

function gemm_sizes_for(::Type{T}, full::Bool) where {T}
    if full
        return T <: Complex ? (128, 256, 512, 1024) : (128, 256, 512, 1024, 2048)
    end
    return (128, 256, 512)
end

# ---------------------------------------------------------------------------
# Worker sample collection
# ---------------------------------------------------------------------------

function time_samples(f::F, reps::Int, reset!::R=nothing) where {F,R}
    if reset! === nothing
        f()
    else
        reset!()
        f()
    end
    # Collect garbage accumulated while constructing inputs, then keep GC from
    # pausing individual repetitions (especially short multithreaded kernels).
    GC.gc()
    GC.enable(false)
    xs = Vector{Float64}(undef, reps)
    try
        for r in 1:reps
            if reset! !== nothing
                reset!()
            end
            t0 = time_ns()
            f()
            xs[r] = (time_ns() - t0) / 1e6
        end
    finally
        GC.enable(true)
    end
    return xs
end

function emit_samples(
    op::String, tp::String, th::Int, m::Int, n::Int, k::Int, xs::Vector{Float64}
)
    for x in xs
        @printf("S\t%s\t%s\t%d\t%d\t%d\t%d\t%.6f\n", op, tp, th, m, n, k, x)
    end
    return nothing
end

function run_julia_worker()
    ensure_worker_threads(maximum(THREADS))
    max_t = maximum(THREADS)
    for (ti, T) in enumerate(TYPES)
        tp = type_tag(T)
        jws = JB.Workspace(T, max_t)
        oneT = one(T)
        zeroT = zero(T)
        th_order = isodd(ti) ? collect(THREADS) : reverse(collect(THREADS))
        for th in th_order
            for n in gemm_sizes_for(T, full)
                A = rand_vec(T, n * n, 1)
                B = rand_vec(T, n * n, 2)
                C = zeros(T, n * n)
                work = 2.0 * n^3
                reps = reps_for(work)
                f =
                    () -> JB.gemm!(
                        jws,
                        C,
                        n,
                        A,
                        n,
                        B,
                        n,
                        n,
                        n,
                        n,
                        oneT,
                        zeroT;
                        transa='N',
                        transb='N',
                        threads=th,
                    )
                emit_samples("gemm_nn", tp, th, n, n, n, time_samples(f, reps))
            end

            nv = 512
            gemm_variants = (
                ("gemm_nt", 'N', 'T'), ("gemm_tn", 'T', 'N'), ("gemm_tt", 'T', 'T')
            )
            if T <: Complex
                gemm_variants = (gemm_variants..., ("gemm_nc", 'N', 'C'))
            end
            for (op, ta, tb) in gemm_variants
                A = rand_vec(T, nv * nv, 1)
                B = rand_vec(T, nv * nv, 2)
                C = zeros(T, nv * nv)
                work = 2.0 * nv^3
                reps = reps_for(work)
                f =
                    () -> JB.gemm!(
                        jws,
                        C,
                        nv,
                        A,
                        nv,
                        B,
                        nv,
                        nv,
                        nv,
                        nv,
                        oneT,
                        zeroT;
                        transa=ta,
                        transb=tb,
                        threads=th,
                    )
                emit_samples(op, tp, th, nv, nv, nv, time_samples(f, reps))
            end

            for (n, k) in ((256, 128), (512, 256))
                work = Float64(n^2 * k)
                reps = reps_for(work)
                for (op, uplo, tr) in (
                    ("syrk_lower", 'L', 'N'),
                    ("syrk_upper", 'U', 'N'),
                    ("syrk_lower_t", 'L', 'T'),
                    ("syrk_upper_t", 'U', 'T'),
                )
                    rows, cols = tr == 'N' ? (n, k) : (k, n)
                    A = rand_vec(T, rows * cols, 3)
                    C = zeros(T, n * n)
                    f =
                        () -> JB.syrk!(
                            jws,
                            C,
                            n,
                            A,
                            cols,
                            n,
                            k,
                            oneT,
                            zeroT;
                            uplo=uplo,
                            trans=tr,
                            threads=th,
                        )
                    emit_samples(op, tp, th, n, n, k, time_samples(f, reps))
                end
                for (op, uplo) in (("syr2k_lower", 'L'), ("syr2k_upper", 'U'))
                    A = rand_vec(T, n * k, 4)
                    B = rand_vec(T, n * k, 5)
                    C = zeros(T, n * n)
                    f =
                        () -> JB.syr2k!(
                            jws,
                            C,
                            n,
                            A,
                            k,
                            B,
                            k,
                            n,
                            k,
                            oneT,
                            zeroT;
                            uplo=uplo,
                            trans='N',
                            threads=th,
                        )
                    emit_samples(op, tp, th, n, n, k, time_samples(f, reps))
                end
                if T <: Complex
                    real_one = one(real(T))
                    real_zero = zero(real(T))
                    for (op, uplo, tr) in (
                        ("herk_lower", 'L', 'N'),
                        ("herk_upper", 'U', 'N'),
                        ("herk_lower_c", 'L', 'C'),
                    )
                        rows, cols = tr == 'N' ? (n, k) : (k, n)
                        A = rand_vec(T, rows * cols, 6)
                        C = zeros(T, n * n)
                        f =
                            () -> JB.herk!(
                                jws,
                                C,
                                n,
                                A,
                                cols,
                                n,
                                k,
                                real_one,
                                real_zero;
                                uplo=uplo,
                                trans=tr,
                                threads=th,
                            )
                        emit_samples(op, tp, th, n, n, k, time_samples(f, reps))
                    end
                    for (op, uplo) in (("her2k_lower", 'L'), ("her2k_upper", 'U'))
                        A = rand_vec(T, n * k, 7)
                        B = rand_vec(T, n * k, 8)
                        C = zeros(T, n * n)
                        f =
                            () -> JB.her2k!(
                                jws,
                                C,
                                n,
                                A,
                                k,
                                B,
                                k,
                                n,
                                k,
                                oneT,
                                real_zero;
                                uplo=uplo,
                                trans='N',
                                threads=th,
                            )
                        emit_samples(op, tp, th, n, n, k, time_samples(f, reps))
                    end
                end
            end

            ns = 512
            symm_ops = (
                ("symm_left_lower", false, 'L', 'L'), ("symm_right_upper", false, 'R', 'U')
            )
            if T <: Complex
                symm_ops = (
                    symm_ops...,
                    ("hemm_left_lower", true, 'L', 'L'),
                    ("hemm_right_upper", true, 'R', 'U'),
                )
            end
            for (op, herm, side, uplo) in symm_ops
                A = if uplo == 'L'
                    fill_lower!(rand_vec(T, ns * ns, 9), ns, 9)
                else
                    fill_upper!(rand_vec(T, ns * ns, 9), ns, 9)
                end
                B = rand_vec(T, ns * ns, 10)
                C = zeros(T, ns * ns)
                work = 2.0 * ns^3
                reps = reps_for(work)
                f_jb = herm ? JB.hemm! : JB.symm!
                f =
                    () -> f_jb(
                        jws,
                        C,
                        ns,
                        A,
                        ns,
                        B,
                        ns,
                        ns,
                        ns,
                        oneT,
                        zeroT;
                        side=side,
                        uplo=uplo,
                        threads=th,
                    )
                emit_samples(op, tp, th, ns, ns, ns, time_samples(f, reps))
            end

            nt = 512
            nrhs = 64
            for (op, uplo, tr, unit, trmm) in (
                ("trmm_left_lower", 'L', 'N', 'N', true),
                ("trmm_left_upper", 'U', 'N', 'N', true),
                ("trsm_lower", 'L', 'N', 'N', false),
                ("trsm_upper", 'U', 'N', 'N', false),
                ("trsm_lower_t", 'L', 'T', 'N', false),
                ("trsm_lower_unit", 'L', 'N', 'U', false),
            )
                A = if uplo == 'L'
                    fill_lower!(rand_vec(T, nt * nt, 11), nt, 11)
                else
                    fill_upper!(rand_vec(T, nt * nt, 11), nt, 11)
                end
                X0 = rand_vec(T, nt * nrhs, 12)
                X = copy(X0)
                work = Float64(nt * nt * nrhs)
                reps = reps_for(work)
                f = if trmm
                    () -> JB.trmm!(
                        jws,
                        A,
                        nt,
                        X,
                        nrhs,
                        nt,
                        nrhs,
                        oneT;
                        side='L',
                        uplo=uplo,
                        transa=tr,
                        diag=unit,
                        threads=th,
                    )
                else
                    () -> JB.trsm!(
                        jws,
                        A,
                        nt,
                        X,
                        nrhs,
                        nt,
                        nrhs,
                        oneT;
                        side='L',
                        uplo=uplo,
                        transa=tr,
                        diag=unit,
                        threads=th,
                    )
                end
                emit_samples(
                    op, tp, th, nt, nt, nrhs, time_samples(f, reps, () -> copyto!(X, X0))
                )
            end
            for (op, uplo) in (("trsm_right_lower", 'L'), ("trsm_right_upper", 'U'))
                A = if uplo == 'L'
                    fill_lower!(rand_vec(T, nrhs * nrhs, 13), nrhs, 13)
                else
                    fill_upper!(rand_vec(T, nrhs * nrhs, 13), nrhs, 13)
                end
                X0 = rand_vec(T, nt * nrhs, 14)
                X = copy(X0)
                work = Float64(nt * nrhs * nrhs)
                reps = reps_for(work)
                f =
                    () -> JB.trsm!(
                        jws,
                        A,
                        nrhs,
                        X,
                        nrhs,
                        nt,
                        nrhs,
                        oneT;
                        side='R',
                        uplo=uplo,
                        transa='N',
                        diag='N',
                        threads=th,
                    )
                emit_samples(
                    op, tp, th, nt, nrhs, nrhs, time_samples(f, reps, () -> copyto!(X, X0))
                )
            end

            # Sugar API overhead: low-level equivalent vs sugar call (Julia-Julia).
            for n in gemm_sizes_for(T, full)
                av = rand_vec(T, n * n, 1)
                bv = rand_vec(T, n * n, 2)
                cv = zeros(T, n * n)
                Am = reshape(av, n, n)
                Bm = reshape(bv, n, n)
                Cm = reshape(cv, n, n)
                work = 2.0 * n^3
                reps = max(reps_for(work), 25)
                f_low =
                    () -> JB.gemm!(
                        jws,
                        cv,
                        n,
                        bv,
                        n,
                        av,
                        n,
                        n,
                        n,
                        n,
                        oneT,
                        zeroT;
                        transa='N',
                        transb='N',
                        threads=th,
                    )
                f_sug = () -> gemm!(Cm, Am, Bm, oneT, zeroT; threads=th)
                emit_samples("jlow_gemm_nn", tp, th, n, n, n, time_samples(f_low, reps))
                emit_samples("jsugar_gemm_nn", tp, th, n, n, n, time_samples(f_sug, reps))
            end
            let n = 512
                av = rand_vec(T, n * n, 1)
                pv = rand_vec(T, n * n, 2)
                cv = zeros(T, n * n)
                Am = reshape(av, n, n)
                P = reshape(pv, n, n)
                Cm = reshape(cv, n, n)
                work = 2.0 * n^3
                reps = max(reps_for(work), 25)
                f_low =
                    () -> JB.gemm!(
                        jws,
                        cv,
                        n,
                        pv,
                        n,
                        av,
                        n,
                        n,
                        n,
                        n,
                        oneT,
                        zeroT;
                        transa='T',
                        transb='N',
                        threads=th,
                    )
                f_sug = () -> gemm!(Cm, Am, transpose(P), oneT, zeroT; threads=th)
                emit_samples("jlow_gemm_nt", tp, th, n, n, n, time_samples(f_low, reps))
                emit_samples("jsugar_gemm_nt", tp, th, n, n, n, time_samples(f_sug, reps))
            end
            for (n, k) in ((256, 128), (512, 256))
                work = Float64(n^2 * k)
                reps = max(reps_for(work), 25)
                for (op, uplo, tr) in (
                    ("syrk_lower", :L, :N),
                    ("syrk_upper", :U, :N),
                    ("syrk_lower_t", :L, :T),
                    ("syrk_upper_t", :U, :T),
                )
                    rows, cols = tr === :N ? (n, k) : (k, n)
                    av = rand_vec(T, rows * cols, 3)
                    cv = zeros(T, n * n)
                    Am = reshape(av, rows, cols)
                    Cm = reshape(cv, n, n)
                    low_uplo = uplo === :L ? 'U' : 'L'
                    low_tr = tr === :N ? 'T' : 'N'
                    f_low =
                        () -> JB.syrk!(
                            jws,
                            cv,
                            n,
                            av,
                            rows,
                            n,
                            k,
                            oneT,
                            zeroT;
                            uplo=low_uplo,
                            trans=low_tr,
                            threads=th,
                        )
                    f_sug =
                        () -> syrk!(Cm, Am, oneT, zeroT; uplo=uplo, trans=tr, threads=th)
                    emit_samples("jlow_" * op, tp, th, n, n, k, time_samples(f_low, reps))
                    emit_samples("jsugar_" * op, tp, th, n, n, k, time_samples(f_sug, reps))
                end
            end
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
                    av = if uplo === :L
                        fill_lower!(rand_vec(T, ad * ad, 11), ad, 11)
                    else
                        fill_upper!(rand_vec(T, ad * ad, 11), ad, 11)
                    end
                    xv0 = rand_vec(T, nt * nrhs, 12)
                    xv = copy(xv0)
                    work = Float64(nt * nrhs * (side === :L ? nt : nrhs))
                    reps = max(reps_for(work), 25)
                    Am = reshape(av, ad, ad)
                    Xm = reshape(xv, nt, nrhs)
                    low_side = side === :L ? 'R' : 'L'
                    low_uplo = uplo === :L ? 'U' : 'L'
                    f_low =
                        () -> JB.trsm!(
                            jws,
                            av,
                            ad,
                            xv,
                            nt,
                            nrhs,
                            nt,
                            oneT;
                            side=low_side,
                            uplo=low_uplo,
                            transa=tr,
                            diag=diag,
                            threads=th,
                        )
                    f_sug =
                        () -> trsm!(
                            Am,
                            Xm,
                            oneT;
                            side=side,
                            uplo=uplo,
                            transa=tr,
                            diag=diag,
                            threads=th,
                        )
                    if side === :L
                        emit_samples(
                            "jlow_" * op,
                            tp,
                            th,
                            nt,
                            nt,
                            nrhs,
                            time_samples(f_low, reps, () -> copyto!(xv, xv0)),
                        )
                        emit_samples(
                            "jsugar_" * op,
                            tp,
                            th,
                            nt,
                            nt,
                            nrhs,
                            time_samples(f_sug, reps, () -> copyto!(xv, xv0)),
                        )
                    else
                        emit_samples(
                            "jlow_" * op,
                            tp,
                            th,
                            nt,
                            nrhs,
                            nrhs,
                            time_samples(f_low, reps, () -> copyto!(xv, xv0)),
                        )
                        emit_samples(
                            "jsugar_" * op,
                            tp,
                            th,
                            nt,
                            nrhs,
                            nrhs,
                            time_samples(f_sug, reps, () -> copyto!(xv, xv0)),
                        )
                    end
                end
            end
        end
    end
    return nothing
end

function run_openblas_worker()
    old_threads = BLAS.get_num_threads()
    try
        for (ti, T) in enumerate(TYPES)
            tp = type_tag(T)
            oneT = one(T)
            zeroT = zero(T)
            th_order = isodd(ti) ? collect(THREADS) : reverse(collect(THREADS))
            for th in th_order
                BLAS.set_num_threads(th)
                for n in gemm_sizes_for(T, full)
                    A = rand_vec(T, n * n, 1)
                    B = rand_vec(T, n * n, 2)
                    Ao = to_col(A, n, n)
                    Bo = to_col(B, n, n)
                    Co = zeros(T, n, n)
                    work = 2.0 * n^3
                    reps = reps_for(work)
                    f = () -> BLAS.gemm!('N', 'N', oneT, Ao, Bo, zeroT, Co)
                    emit_samples("gemm_nn", tp, th, n, n, n, time_samples(f, reps))
                end

                nv = 512
                gemm_variants = (
                    ("gemm_nt", 'N', 'T'), ("gemm_tn", 'T', 'N'), ("gemm_tt", 'T', 'T')
                )
                if T <: Complex
                    gemm_variants = (gemm_variants..., ("gemm_nc", 'N', 'C'))
                end
                for (op, ta, tb) in gemm_variants
                    A = rand_vec(T, nv * nv, 1)
                    B = rand_vec(T, nv * nv, 2)
                    Ao = to_col(A, nv, nv)
                    Bo = to_col(B, nv, nv)
                    Co = zeros(T, nv, nv)
                    work = 2.0 * nv^3
                    reps = reps_for(work)
                    f = () -> BLAS.gemm!(ta, tb, oneT, Ao, Bo, zeroT, Co)
                    emit_samples(op, tp, th, nv, nv, nv, time_samples(f, reps))
                end

                for (n, k) in ((256, 128), (512, 256))
                    work = Float64(n^2 * k)
                    reps = reps_for(work)
                    for (op, uplo, tr) in (
                        ("syrk_lower", 'L', 'N'),
                        ("syrk_upper", 'U', 'N'),
                        ("syrk_lower_t", 'L', 'T'),
                        ("syrk_upper_t", 'U', 'T'),
                    )
                        rows, cols = tr == 'N' ? (n, k) : (k, n)
                        A = rand_vec(T, rows * cols, 3)
                        Ao = to_col(A, rows, cols)
                        Co = zeros(T, n, n)
                        f = () -> BLAS.syrk!(uplo, tr, oneT, Ao, zeroT, Co)
                        emit_samples(op, tp, th, n, n, k, time_samples(f, reps))
                    end
                    for (op, uplo) in (("syr2k_lower", 'L'), ("syr2k_upper", 'U'))
                        A = rand_vec(T, n * k, 4)
                        B = rand_vec(T, n * k, 5)
                        Ao = to_col(A, n, k)
                        Bo = to_col(B, n, k)
                        Co = zeros(T, n, n)
                        f = () -> BLAS.syr2k!(uplo, 'N', oneT, Ao, Bo, zeroT, Co)
                        emit_samples(op, tp, th, n, n, k, time_samples(f, reps))
                    end
                    if T <: Complex
                        real_one = one(real(T))
                        real_zero = zero(real(T))
                        for (op, uplo, tr) in (
                            ("herk_lower", 'L', 'N'),
                            ("herk_upper", 'U', 'N'),
                            ("herk_lower_c", 'L', 'C'),
                        )
                            rows, cols = tr == 'N' ? (n, k) : (k, n)
                            A = rand_vec(T, rows * cols, 6)
                            Ao = to_col(A, rows, cols)
                            Co = zeros(T, n, n)
                            f = () -> BLAS.herk!(uplo, tr, real_one, Ao, real_zero, Co)
                            emit_samples(op, tp, th, n, n, k, time_samples(f, reps))
                        end
                        for (op, uplo) in (("her2k_lower", 'L'), ("her2k_upper", 'U'))
                            A = rand_vec(T, n * k, 7)
                            B = rand_vec(T, n * k, 8)
                            Ao = to_col(A, n, k)
                            Bo = to_col(B, n, k)
                            Co = zeros(T, n, n)
                            f = () -> BLAS.her2k!(uplo, 'N', oneT, Ao, Bo, real_zero, Co)
                            emit_samples(op, tp, th, n, n, k, time_samples(f, reps))
                        end
                    end
                end

                ns = 512
                symm_ops = (
                    ("symm_left_lower", false, 'L', 'L'),
                    ("symm_right_upper", false, 'R', 'U'),
                )
                if T <: Complex
                    symm_ops = (
                        symm_ops...,
                        ("hemm_left_lower", true, 'L', 'L'),
                        ("hemm_right_upper", true, 'R', 'U'),
                    )
                end
                for (op, herm, side, uplo) in symm_ops
                    A = if uplo == 'L'
                        fill_lower!(rand_vec(T, ns * ns, 9), ns, 9)
                    else
                        fill_upper!(rand_vec(T, ns * ns, 9), ns, 9)
                    end
                    B = rand_vec(T, ns * ns, 10)
                    Ao = to_col(A, ns, ns)
                    Bo = to_col(B, ns, ns)
                    Co = zeros(T, ns, ns)
                    work = 2.0 * ns^3
                    reps = reps_for(work)
                    f_ob = herm ? BLAS.hemm! : BLAS.symm!
                    f = () -> f_ob(side, uplo, oneT, Ao, Bo, zeroT, Co)
                    emit_samples(op, tp, th, ns, ns, ns, time_samples(f, reps))
                end

                nt = 512
                nrhs = 64
                for (op, uplo, tr, unit, trmm) in (
                    ("trmm_left_lower", 'L', 'N', 'N', true),
                    ("trmm_left_upper", 'U', 'N', 'N', true),
                    ("trsm_lower", 'L', 'N', 'N', false),
                    ("trsm_upper", 'U', 'N', 'N', false),
                    ("trsm_lower_t", 'L', 'T', 'N', false),
                    ("trsm_lower_unit", 'L', 'N', 'U', false),
                )
                    A = if uplo == 'L'
                        fill_lower!(rand_vec(T, nt * nt, 11), nt, 11)
                    else
                        fill_upper!(rand_vec(T, nt * nt, 11), nt, 11)
                    end
                    X0 = rand_vec(T, nt * nrhs, 12)
                    Xo0 = to_col(X0, nt, nrhs)
                    Xo = copy(Xo0)
                    Ao = to_col(A, nt, nt)
                    work = Float64(nt * nt * nrhs)
                    reps = reps_for(work)
                    f = if trmm
                        () -> BLAS.trmm!('L', uplo, tr, unit, oneT, Ao, Xo)
                    else
                        () -> BLAS.trsm!('L', uplo, tr, unit, oneT, Ao, Xo)
                    end
                    emit_samples(
                        op,
                        tp,
                        th,
                        nt,
                        nt,
                        nrhs,
                        time_samples(f, reps, () -> copyto!(Xo, Xo0)),
                    )
                end
                for (op, uplo) in (("trsm_right_lower", 'L'), ("trsm_right_upper", 'U'))
                    A = if uplo == 'L'
                        fill_lower!(rand_vec(T, nrhs * nrhs, 13), nrhs, 13)
                    else
                        fill_upper!(rand_vec(T, nrhs * nrhs, 13), nrhs, 13)
                    end
                    X0 = rand_vec(T, nt * nrhs, 14)
                    Xo0 = to_col(X0, nt, nrhs)
                    Xo = copy(Xo0)
                    Ao = to_col(A, nrhs, nrhs)
                    work = Float64(nt * nrhs * nrhs)
                    reps = reps_for(work)
                    f = () -> BLAS.trsm!('R', uplo, 'N', 'N', oneT, Ao, Xo)
                    emit_samples(
                        op,
                        tp,
                        th,
                        nt,
                        nrhs,
                        nrhs,
                        time_samples(f, reps, () -> copyto!(Xo, Xo0)),
                    )
                end
            end
        end
    finally
        BLAS.set_num_threads(old_threads)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Parent orchestration: isolated, pinned, alternating-order rounds
# ---------------------------------------------------------------------------

const KEY = Tuple{String,String,Int,Int,Int,Int}

function zig_bench_path()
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
    return zbin
end

function julia_worker_cmd(worker::String, th::Int)
    julia = Base.julia_cmd()
    proj = dirname(Base.active_project())
    args = String["--threads=" * string(th), "--worker=" * worker]
    full && push!(args, "--full")
    cmd = `$julia --startup-file=no --project=$proj $(@__FILE__) $args`
    cmd = addenv(
        cmd,
        "JULIA_NUM_THREADS" => (worker == "julia" ? string(th) : "1"),
        "JULIA_THREAD_SLEEP_THRESHOLD" => "1000",
        "JABR_BENCH_CHILD" => "1",
        "JABR_BENCH_PIN" => (PIN_CORES ? "1" : "0"),
    )
    if PIN_CORES && Sys.islinux() && Sys.which("taskset") !== nothing
        cmd = `taskset -c $(PIN_CPU_LIST[]) $cmd`
    end
    return cmd
end

function zig_worker_cmd(th::Int)
    zbin = zig_bench_path()
    thr = "--threads=" * string(th)
    cmd = full ? `$zbin --raw --full $thr` : `$zbin --raw $thr`
    if PIN_CORES && Sys.islinux() && Sys.which("taskset") !== nothing
        cmd = `taskset -c $(PIN_CPU_LIST[]) $cmd`
    end
    return cmd
end

function record_samples!(raw::Dict{KEY,Vector{Float64}}, out::String)
    count = 0
    for line in split(chomp(out), '\n')
        isempty(line) && continue
        parts = split(line, '\t')
        if length(parts) != 8 || parts[1] != "S"
            error("malformed worker sample line: $(repr(line))")
        end
        op = String(parts[2])
        tp = String(parts[3])
        th = parse(Int, parts[4])
        m = parse(Int, parts[5])
        n = parse(Int, parts[6])
        k = parse(Int, parts[7])
        ms = parse(Float64, parts[8])
        key = (op, tp, th, m, n, k)
        push!(get!(raw, key, Float64[]), ms)
        count += 1
    end
    count > 0 || error("worker produced no samples")
    return count
end

function run_worker_process(cmd::Cmd; label::String)
    out = read(cmd, String)
    return out
end

function collect_all_samples()
    jraw = Dict{KEY,Vector{Float64}}()
    oraw = Dict{KEY,Vector{Float64}}()
    zraw = Dict{KEY,Vector{Float64}}()
    for round in 1:ROUNDS
        order = isodd(round) ? ("julia", "zig", "openblas") : ("openblas", "zig", "julia")
        th_order = isodd(round) ? collect(THREADS) : reverse(collect(THREADS))
        for th in th_order, w in order
            println(stderr, "round $round/$ROUNDS: running $w worker ($th thread(s)) ...")
            flush(stderr)
            cmd = if w == "zig"
                zig_worker_cmd(th)
            else
                julia_worker_cmd(w, th)
            end
            out = run_worker_process(cmd; label=w)
            target = w == "julia" ? jraw : (w == "openblas" ? oraw : zraw)
            n = record_samples!(target, out)
            println(
                stderr,
                "round $round/$ROUNDS: $w worker ($th thread(s)) produced $n samples",
            )
            flush(stderr)
        end
    end
    return jraw, oraw, zraw
end

struct TimingStats
    min::Float64
    med::Float64
    cv::Float64
end

function stats_from_samples(xs::Vector{Float64})
    isempty(xs) && return TimingStats(0.0, 0.0, 0.0)
    ys = sort(xs)
    mn = ys[1]
    md = if isodd(length(ys))
        ys[(length(ys) + 1) ÷ 2]
    else
        (ys[length(ys) ÷ 2] + ys[length(ys) ÷ 2 + 1]) / 2
    end
    mean = sum(ys) / length(ys)
    var = length(ys) > 1 ? sum((y - mean)^2 for y in ys) / (length(ys) - 1) : 0.0
    cv = mean > 0 ? sqrt(var) / mean * 100.0 : 0.0
    return TimingStats(mn, md, cv)
end

function op_base(op::String)
    for p in ("jsugar_", "sugar_", "jlow_")
        if startswith(op, p)
            return op[(length(p) + 1):end]
        end
    end
    return op
end

# Real flops for one call. A complex multiply-add costs 4x a real one, and
# SYR2K/HER2K do two rank-k products per call.
function work_for(op::String, tp::String, m::Int, n::Int, k::Int)
    base = op_base(op)
    f = tp in ("c64", "c32") ? 4.0 : 1.0
    if startswith(base, "gemm_") ||
        startswith(base, "symm_") ||
        startswith(base, "hemm_") ||
        startswith(base, "syr2k_") ||
        startswith(base, "her2k_")
        return f * 2.0 * m * n * k
    end
    return f * Float64(m) * n * k
end

function emit_row(key, sz, jres, zres, ores)
    jms, jgf = jres[key]
    haskey(zres, key) || error("Zig benchmark produced no row for $key")
    zms, zgf = zres[key]
    oms, ogf = ores[key]
    @printf(
        "| %s | %s | %.3f | %.3f | %.3f | %.1f | %.1f | %.1f | %.2fx | %.2fx |\n",
        key[1],
        sz,
        jms,
        zms,
        oms,
        jgf,
        zgf,
        ogf,
        jms / oms,
        zms / oms
    )
end

function emit_sugar_overhead(jstats, zstats)
    println("### Sugar API overhead\n")
    println(
        "Low-level equivalent vs sugar API at the benchmarked sizes (ratio is sugar/low-level; values near 1.00x mean no measurable overhead).\n",
    )
    println(
        "| Kernel | Size | Type | Threads | Julia low ms | Julia sugar ms | Julia ratio | Zig low ms | Zig sugar ms | Zig ratio |",
    )
    println("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for th in THREADS, T in TYPES
        tp = type_tag(T)
        rowkeys = sort(
            [
                k for k in Base.keys(jstats) if
                startswith(k[1], "jlow_") && k[2] == tp && k[3] == th
            ];
            by=k -> (k[1], k[4], k[5], k[6]),
        )
        for key in rowkeys
            low_op, tp, thk, m, n, k = key
            base_op = low_op[(length("jlow_") + 1):end]
            sug_key = ("jsugar_" * base_op, tp, thk, m, n, k)
            haskey(jstats, sug_key) || continue
            sz = size_label(base_op, m, n, k)
            jl = jstats[key].min
            js = jstats[sug_key].min
            zl_key = (base_op, tp, thk, m, n, k)
            zs_key = ("sugar_" * base_op, tp, thk, m, n, k)
            if haskey(zstats, zl_key) && haskey(zstats, zs_key)
                zl = zstats[zl_key].min
                zs = zstats[zs_key].min
                @printf(
                    "| %s | %s | %s | %d | %.3f | %.3f | %.2fx | %.3f | %.3f | %.2fx |\n",
                    base_op,
                    sz,
                    T,
                    thk,
                    jl,
                    js,
                    js / jl,
                    zl,
                    zs,
                    zs / zl
                )
            else
                @printf(
                    "| %s | %s | %s | %d | %.3f | %.3f | %.2fx | - | - | - |\n",
                    base_op,
                    sz,
                    T,
                    thk,
                    jl,
                    js,
                    js / jl
                )
            end
        end
    end
    println()
    return nothing
end

function size_label(op, m, n, k)
    if startswith(op, "gemm_") || startswith(op, "symm_") || startswith(op, "hemm_")
        return "$(m)³"
    elseif startswith(op, "syrk_") ||
        startswith(op, "syr2k_") ||
        startswith(op, "herk_") ||
        startswith(op, "her2k_")
        return "$(m)×$(k)"
    else
        return "$(m)×$(k)"
    end
end

function emit_dispersion(jstats, ostats, zstats)
    println("### Timing dispersion\n")
    println(
        "Representative kernels: samples pooled across alternating-order paired rounds; each entry is `min / median / CV%` (CV is standard deviation / mean of the per-repetition samples).\n",
    )
    println(
        "| Threads | Type | Kernel | Size | Julia min / med / CV% | Zig min / med / CV% | OpenBLAS min / med / CV% |",
    )
    println("| --- | --- | --- | --- | --- | --- | --- |")
    selected = (
        ("gemm_nn", 512, 512, 512),
        ("syrk_lower", 512, 512, 256),
        ("trsm_lower", 512, 512, 64),
        ("trsm_right_upper", 512, 64, 64),
    )
    for th in THREADS, tp in ("f64", "f32", "c64", "c32")
        for (op, m, n, k) in selected
            key = (op, tp, th, m, n, k)
            haskey(jstats, key) && haskey(ostats, key) && haskey(zstats, key) || continue
            js, os, zs = jstats[key], ostats[key], zstats[key]
            @printf(
                "| %d | %s | %s | %d%s%d | %.4f / %.4f / %.1f%% | %.4f / %.4f / %.1f%% | %.4f / %.4f / %.1f%% |\n",
                th,
                tp,
                op,
                m,
                "x",
                k,
                js.min,
                js.med,
                js.cv,
                zs.min,
                zs.med,
                zs.cv,
                os.min,
                os.med,
                os.cv
            )
        end
    end
    println()
    return nothing
end

function build_candidate(raw::Dict{KEY,Vector{Float64}}; skip_prefix=())
    stats = Dict{KEY,TimingStats}()
    res = Dict{KEY,Tuple{Float64,Float64}}()
    for (key, xs) in raw
        st = stats_from_samples(xs)
        stats[key] = st
        op, tp, th, m, n, k = key
        any(p -> startswith(op, p), skip_prefix) && continue
        work = work_for(op, tp, m, n, k)
        res[key] = (st.min, work / (st.min * 1e6))
    end
    return stats, res
end

function main()
    if WORKER !== nothing
        WORKER in ("julia", "openblas") ||
            error("unknown worker $(WORKER); expected julia or openblas")
        PIN_CORES && pin_to_performance_cores()
        if WORKER == "julia"
            run_julia_worker()
        else
            run_openblas_worker()
        end
        return nothing
    end

    PIN_CORES && pin_to_performance_cores()
    jraw, oraw, zraw = collect_all_samples()
    jstats, jres = build_candidate(jraw; skip_prefix=("jlow_", "jsugar_"))
    ostats, ores = build_candidate(oraw)
    zstats, zres = build_candidate(zraw; skip_prefix=("sugar_",))

    for th in THREADS, T in TYPES
        tp = type_tag(T)
        println("### ", th, " thread ", T, "\n")
        println(
            "| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |",
        )
        println("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        rowkeys = sort!(
            collect(Iterators.filter(k -> k[2] == tp && k[3] == th, keys(jres)));
            by=k -> (k[1], k[4], k[5], k[6]),
        )
        for key in rowkeys
            emit_row(key, size_label(key[1], key[4], key[5], key[6]), jres, zres, ores)
        end
        println()
    end
    emit_sugar_overhead(jstats, zstats)
    emit_dispersion(jstats, ostats, zstats)
    return nothing
end

main()
