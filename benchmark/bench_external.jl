# Optional cross-library BLAS-3 comparison.
#
# Compares Jabr's Julia kernels, the native Zig benchmark binary, OpenBLAS
# (Julia stdlib), Intel MKL, and BLIS using the same isolated-worker,
# paired/alternating-round methodology as `bench_blas3.jl`.  No extra Julia
# packages are required; MKL and BLIS are loaded directly as CBLAS shared
# libraries through `Libdl`.
#
# Library discovery:
#   * MKL:  set JABR_MKL_LIB=/path/to/mkl_rt.2.dll (or libmkl_rt.so), or let
#           the script search ~/.julia/artifacts for `mkl_rt*`.
#   * BLIS: set JABR_BLIS_LIB=/path/to/libblis.4.dll (or libblis.so), or set
#           JABR_BLIS_DIR to a directory containing the shared library.
#   * Zig:  build `native/zig-out/bin/bench_blas3` or set JABR_ZIG_BENCH.
#
# Usage:
#   julia --startup-file=no --project=. benchmark/bench_external.jl --pin --threads=4,8 --rounds=2

using Jabr
using LinearAlgebra
using Printf
using Libdl

const JB = Jabr.JuliaBlas3
const PKG_DIR = normpath(joinpath(@__DIR__, ".."))
const TYPES = (Float64, Float32, ComplexF64, ComplexF32)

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

function parse_threads_arg(args)
    spec = "4,8"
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

const THREADS = parse_threads_arg(ARGS)
const ROUNDS = parse_rounds_arg(ARGS)
const WORKER = parse_worker_arg(ARGS)
const PIN_CORES = ("--pin" in ARGS) || (get(ENV, "JABR_EXTERNAL_PIN", "0") == "1")

if WORKER === nothing &&
    Threads.nthreads() > 1 &&
    get(ENV, "JABR_EXTERNAL_SINGLE", "0") != "1"
    julia = Base.julia_cmd()
    proj = dirname(Base.active_project())
    cmd = `$julia --startup-file=no --project=$proj $(@__FILE__) $(ARGS)`
    cmd = addenv(cmd, "JULIA_NUM_THREADS" => "1", "JABR_EXTERNAL_SINGLE" => "1")
    run(cmd)
    exit()
end

function find_mkl_lib()
    envp = get(ENV, "JABR_MKL_LIB", "")
    !isempty(envp) && isfile(envp) && return envp
    depot = get(ENV, "JULIA_DEPOT_PATH", joinpath(homedir(), ".julia"))
    for root in split(depot, Sys.iswindows() ? ';' : ':')
        isempty(root) && continue
        dir = joinpath(root, "artifacts")
        isdir(dir) || continue
        found = String[]
        for d in readdir(dir; join=true)
            for sub in ("bin", "lib", "lib64")
                sdir = joinpath(d, sub)
                isdir(sdir) || continue
                for f in readdir(sdir)
                    low = lowercase(f)
                    if Sys.iswindows()
                        startswith(low, "mkl_rt") &&
                            endswith(low, ".dll") &&
                            push!(found, joinpath(sdir, f))
                    else
                        startswith(low, "libmkl_rt") &&
                            occursin(".so", low) &&
                            push!(found, joinpath(sdir, f))
                    end
                end
            end
        end
        isempty(found) || return sort(found)[end]
    end
    return nothing
end

function find_blis_lib()
    envp = get(ENV, "JABR_BLIS_LIB", "")
    !isempty(envp) && isfile(envp) && return envp
    d = get(ENV, "JABR_BLIS_DIR", "")
    isempty(d) && return nothing
    isdir(d) || return nothing
    for f in readdir(d; join=true)
        low = lowercase(basename(f))
        if Sys.iswindows()
            occursin("blis", low) && endswith(low, ".dll") && return f
        else
            occursin("blis", low) && occursin(".so", low) && return f
        end
    end
    return nothing
end

function zig_bench_path()
    zbin = get(ENV, "JABR_ZIG_BENCH", "")
    if isempty(zbin)
        zbin = joinpath(PKG_DIR, "native", "zig-out", "bin", "bench_blas3")
        if !isfile(zbin) && Sys.iswindows() && isfile(zbin * ".exe")
            zbin = zbin * ".exe"
        end
    end
    return isfile(zbin) ? zbin : nothing
end

function stats_from_samples(xs::Vector{Float64})
    isempty(xs) && return (0.0, 0.0, 0.0)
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
    return (mn, md, cv)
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

# ---------------------------------------------------------------------------
# CBLAS wrappers (row-major, matching Jabr's flat row-major buffers)
# ---------------------------------------------------------------------------

@inline function cblas_gemm!(
    fp::Ptr{Cvoid},
    ::Type{T},
    ta::Cint,
    tb::Cint,
    m::Int,
    n::Int,
    k::Int,
    alpha::T,
    A::Vector{T},
    lda::Int,
    B::Vector{T},
    ldb::Int,
    beta::T,
    C::Vector{T},
    ldc::Int,
) where {T}
    if T === Float64
        GC.@preserve A B C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cdouble,
                    Ptr{Cdouble},
                    Cint,
                    Ptr{Cdouble},
                    Cint,
                    Cdouble,
                    Ptr{Cdouble},
                    Cint,
                ),
                101,
                ta,
                tb,
                m,
                n,
                k,
                alpha,
                pointer(A),
                lda,
                pointer(B),
                ldb,
                beta,
                pointer(C),
                ldc,
            )
        end
    elseif T === Float32
        GC.@preserve A B C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cfloat,
                    Ptr{Cfloat},
                    Cint,
                    Ptr{Cfloat},
                    Cint,
                    Cfloat,
                    Ptr{Cfloat},
                    Cint,
                ),
                101,
                ta,
                tb,
                m,
                n,
                k,
                alpha,
                pointer(A),
                lda,
                pointer(B),
                ldb,
                beta,
                pointer(C),
                ldc,
            )
        end
    elseif T === ComplexF64
        GC.@preserve A B C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Ptr{ComplexF64},
                    Ptr{ComplexF64},
                    Cint,
                    Ptr{ComplexF64},
                    Cint,
                    Ptr{ComplexF64},
                    Ptr{ComplexF64},
                    Cint,
                ),
                101,
                ta,
                tb,
                m,
                n,
                k,
                Ref(alpha),
                pointer(A),
                lda,
                pointer(B),
                ldb,
                Ref(beta),
                pointer(C),
                ldc,
            )
        end
    else
        GC.@preserve A B C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Ptr{ComplexF32},
                    Ptr{ComplexF32},
                    Cint,
                    Ptr{ComplexF32},
                    Cint,
                    Ptr{ComplexF32},
                    Ptr{ComplexF32},
                    Cint,
                ),
                101,
                ta,
                tb,
                m,
                n,
                k,
                Ref(alpha),
                pointer(A),
                lda,
                pointer(B),
                ldb,
                Ref(beta),
                pointer(C),
                ldc,
            )
        end
    end
    return nothing
end

@inline function cblas_syrk!(
    fp::Ptr{Cvoid},
    ::Type{T},
    uplo::Cint,
    trans::Cint,
    n::Int,
    k::Int,
    alpha::T,
    A::Vector{T},
    lda::Int,
    beta::T,
    C::Vector{T},
    ldc::Int,
) where {T}
    if T === Float64
        GC.@preserve A C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cdouble,
                    Ptr{Cdouble},
                    Cint,
                    Cdouble,
                    Ptr{Cdouble},
                    Cint,
                ),
                101,
                uplo,
                trans,
                n,
                k,
                alpha,
                pointer(A),
                lda,
                beta,
                pointer(C),
                ldc,
            )
        end
    elseif T === Float32
        GC.@preserve A C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cfloat,
                    Ptr{Cfloat},
                    Cint,
                    Cfloat,
                    Ptr{Cfloat},
                    Cint,
                ),
                101,
                uplo,
                trans,
                n,
                k,
                alpha,
                pointer(A),
                lda,
                beta,
                pointer(C),
                ldc,
            )
        end
    elseif T === ComplexF64
        GC.@preserve A C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Ptr{ComplexF64},
                    Ptr{ComplexF64},
                    Cint,
                    Ptr{ComplexF64},
                    Ptr{ComplexF64},
                    Cint,
                ),
                101,
                uplo,
                trans,
                n,
                k,
                Ref(alpha),
                pointer(A),
                lda,
                Ref(beta),
                pointer(C),
                ldc,
            )
        end
    else
        GC.@preserve A C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Ptr{ComplexF32},
                    Ptr{ComplexF32},
                    Cint,
                    Ptr{ComplexF32},
                    Ptr{ComplexF32},
                    Cint,
                ),
                101,
                uplo,
                trans,
                n,
                k,
                Ref(alpha),
                pointer(A),
                lda,
                Ref(beta),
                pointer(C),
                ldc,
            )
        end
    end
    return nothing
end

@inline function cblas_syr2k!(
    fp::Ptr{Cvoid},
    ::Type{T},
    uplo::Cint,
    trans::Cint,
    n::Int,
    k::Int,
    alpha::T,
    A::Vector{T},
    lda::Int,
    B::Vector{T},
    ldb::Int,
    beta::T,
    C::Vector{T},
    ldc::Int,
) where {T}
    if T === Float64
        GC.@preserve A B C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cdouble,
                    Ptr{Cdouble},
                    Cint,
                    Ptr{Cdouble},
                    Cint,
                    Cdouble,
                    Ptr{Cdouble},
                    Cint,
                ),
                101,
                uplo,
                trans,
                n,
                k,
                alpha,
                pointer(A),
                lda,
                pointer(B),
                ldb,
                beta,
                pointer(C),
                ldc,
            )
        end
    elseif T === Float32
        GC.@preserve A B C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cfloat,
                    Ptr{Cfloat},
                    Cint,
                    Ptr{Cfloat},
                    Cint,
                    Cfloat,
                    Ptr{Cfloat},
                    Cint,
                ),
                101,
                uplo,
                trans,
                n,
                k,
                alpha,
                pointer(A),
                lda,
                pointer(B),
                ldb,
                beta,
                pointer(C),
                ldc,
            )
        end
    elseif T === ComplexF64
        GC.@preserve A B C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Ptr{ComplexF64},
                    Ptr{ComplexF64},
                    Cint,
                    Ptr{ComplexF64},
                    Cint,
                    Ptr{ComplexF64},
                    Ptr{ComplexF64},
                    Cint,
                ),
                101,
                uplo,
                trans,
                n,
                k,
                Ref(alpha),
                pointer(A),
                lda,
                pointer(B),
                ldb,
                Ref(beta),
                pointer(C),
                ldc,
            )
        end
    else
        GC.@preserve A B C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Ptr{ComplexF32},
                    Ptr{ComplexF32},
                    Cint,
                    Ptr{ComplexF32},
                    Cint,
                    Ptr{ComplexF32},
                    Ptr{ComplexF32},
                    Cint,
                ),
                101,
                uplo,
                trans,
                n,
                k,
                Ref(alpha),
                pointer(A),
                lda,
                pointer(B),
                ldb,
                Ref(beta),
                pointer(C),
                ldc,
            )
        end
    end
    return nothing
end

@inline function cblas_herk!(
    fp::Ptr{Cvoid},
    ::Type{ComplexF64},
    uplo::Cint,
    trans::Cint,
    n::Int,
    k::Int,
    alpha::Float64,
    A::Vector{ComplexF64},
    lda::Int,
    beta::Float64,
    C::Vector{ComplexF64},
    ldc::Int,
)
    GC.@preserve A C begin
        ccall(
            fp,
            Cvoid,
            (
                Cint,
                Cint,
                Cint,
                Cint,
                Cint,
                Cdouble,
                Ptr{ComplexF64},
                Cint,
                Cdouble,
                Ptr{ComplexF64},
                Cint,
            ),
            101,
            uplo,
            trans,
            n,
            k,
            alpha,
            pointer(A),
            lda,
            beta,
            pointer(C),
            ldc,
        )
    end
    return nothing
end

@inline function cblas_herk!(
    fp::Ptr{Cvoid},
    ::Type{ComplexF32},
    uplo::Cint,
    trans::Cint,
    n::Int,
    k::Int,
    alpha::Float32,
    A::Vector{ComplexF32},
    lda::Int,
    beta::Float32,
    C::Vector{ComplexF32},
    ldc::Int,
)
    GC.@preserve A C begin
        ccall(
            fp,
            Cvoid,
            (
                Cint,
                Cint,
                Cint,
                Cint,
                Cint,
                Cfloat,
                Ptr{ComplexF32},
                Cint,
                Cfloat,
                Ptr{ComplexF32},
                Cint,
            ),
            101,
            uplo,
            trans,
            n,
            k,
            alpha,
            pointer(A),
            lda,
            beta,
            pointer(C),
            ldc,
        )
    end
    return nothing
end

@inline function cblas_her2k!(
    fp::Ptr{Cvoid},
    ::Type{ComplexF64},
    uplo::Cint,
    trans::Cint,
    n::Int,
    k::Int,
    alpha::ComplexF64,
    A::Vector{ComplexF64},
    lda::Int,
    B::Vector{ComplexF64},
    ldb::Int,
    beta::Float64,
    C::Vector{ComplexF64},
    ldc::Int,
)
    GC.@preserve A B C begin
        ccall(
            fp,
            Cvoid,
            (
                Cint,
                Cint,
                Cint,
                Cint,
                Cint,
                Ptr{ComplexF64},
                Ptr{ComplexF64},
                Cint,
                Ptr{ComplexF64},
                Cint,
                Cdouble,
                Ptr{ComplexF64},
                Cint,
            ),
            101,
            uplo,
            trans,
            n,
            k,
            Ref(alpha),
            pointer(A),
            lda,
            pointer(B),
            ldb,
            beta,
            pointer(C),
            ldc,
        )
    end
    return nothing
end

@inline function cblas_her2k!(
    fp::Ptr{Cvoid},
    ::Type{ComplexF32},
    uplo::Cint,
    trans::Cint,
    n::Int,
    k::Int,
    alpha::ComplexF32,
    A::Vector{ComplexF32},
    lda::Int,
    B::Vector{ComplexF32},
    ldb::Int,
    beta::Float32,
    C::Vector{ComplexF32},
    ldc::Int,
)
    GC.@preserve A B C begin
        ccall(
            fp,
            Cvoid,
            (
                Cint,
                Cint,
                Cint,
                Cint,
                Cint,
                Ptr{ComplexF32},
                Ptr{ComplexF32},
                Cint,
                Ptr{ComplexF32},
                Cint,
                Cfloat,
                Ptr{ComplexF32},
                Cint,
            ),
            101,
            uplo,
            trans,
            n,
            k,
            Ref(alpha),
            pointer(A),
            lda,
            pointer(B),
            ldb,
            beta,
            pointer(C),
            ldc,
        )
    end
    return nothing
end

@inline function cblas_symm!(
    fp::Ptr{Cvoid},
    ::Type{T},
    side::Cint,
    uplo::Cint,
    m::Int,
    n::Int,
    alpha::T,
    A::Vector{T},
    lda::Int,
    B::Vector{T},
    ldb::Int,
    beta::T,
    C::Vector{T},
    ldc::Int,
) where {T}
    if T === Float64
        GC.@preserve A B C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cdouble,
                    Ptr{Cdouble},
                    Cint,
                    Ptr{Cdouble},
                    Cint,
                    Cdouble,
                    Ptr{Cdouble},
                    Cint,
                ),
                101,
                side,
                uplo,
                m,
                n,
                alpha,
                pointer(A),
                lda,
                pointer(B),
                ldb,
                beta,
                pointer(C),
                ldc,
            )
        end
    elseif T === Float32
        GC.@preserve A B C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cfloat,
                    Ptr{Cfloat},
                    Cint,
                    Ptr{Cfloat},
                    Cint,
                    Cfloat,
                    Ptr{Cfloat},
                    Cint,
                ),
                101,
                side,
                uplo,
                m,
                n,
                alpha,
                pointer(A),
                lda,
                pointer(B),
                ldb,
                beta,
                pointer(C),
                ldc,
            )
        end
    elseif T === ComplexF64
        GC.@preserve A B C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Ptr{ComplexF64},
                    Ptr{ComplexF64},
                    Cint,
                    Ptr{ComplexF64},
                    Cint,
                    Ptr{ComplexF64},
                    Ptr{ComplexF64},
                    Cint,
                ),
                101,
                side,
                uplo,
                m,
                n,
                Ref(alpha),
                pointer(A),
                lda,
                pointer(B),
                ldb,
                Ref(beta),
                pointer(C),
                ldc,
            )
        end
    else
        GC.@preserve A B C begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Ptr{ComplexF32},
                    Ptr{ComplexF32},
                    Cint,
                    Ptr{ComplexF32},
                    Cint,
                    Ptr{ComplexF32},
                    Ptr{ComplexF32},
                    Cint,
                ),
                101,
                side,
                uplo,
                m,
                n,
                Ref(alpha),
                pointer(A),
                lda,
                pointer(B),
                ldb,
                Ref(beta),
                pointer(C),
                ldc,
            )
        end
    end
    return nothing
end

@inline function cblas_tri!(
    fp::Ptr{Cvoid},
    ::Type{T},
    side::Cint,
    uplo::Cint,
    trans::Cint,
    diag::Cint,
    m::Int,
    n::Int,
    alpha::T,
    A::Vector{T},
    lda::Int,
    B::Vector{T},
    ldb::Int,
) where {T}
    if T === Float64
        GC.@preserve A B begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cdouble,
                    Ptr{Cdouble},
                    Cint,
                    Ptr{Cdouble},
                    Cint,
                ),
                101,
                side,
                uplo,
                trans,
                diag,
                m,
                n,
                alpha,
                pointer(A),
                lda,
                pointer(B),
                ldb,
            )
        end
    elseif T === Float32
        GC.@preserve A B begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cfloat,
                    Ptr{Cfloat},
                    Cint,
                    Ptr{Cfloat},
                    Cint,
                ),
                101,
                side,
                uplo,
                trans,
                diag,
                m,
                n,
                alpha,
                pointer(A),
                lda,
                pointer(B),
                ldb,
            )
        end
    elseif T === ComplexF64
        GC.@preserve A B begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Ptr{ComplexF64},
                    Ptr{ComplexF64},
                    Cint,
                    Ptr{ComplexF64},
                    Cint,
                ),
                101,
                side,
                uplo,
                trans,
                diag,
                m,
                n,
                Ref(alpha),
                pointer(A),
                lda,
                pointer(B),
                ldb,
            )
        end
    else
        GC.@preserve A B begin
            ccall(
                fp,
                Cvoid,
                (
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Cint,
                    Ptr{ComplexF32},
                    Ptr{ComplexF32},
                    Cint,
                    Ptr{ComplexF32},
                    Cint,
                ),
                101,
                side,
                uplo,
                trans,
                diag,
                m,
                n,
                Ref(alpha),
                pointer(A),
                lda,
                pointer(B),
                ldb,
            )
        end
    end
    return nothing
end

function cblas_symbol(h, prefix::String, op::String)
    return Libdl.dlsym(h, Symbol("cblas_", prefix, op))
end

function cblas_prefix(::Type{Float64})
    return "d"
end
function cblas_prefix(::Type{Float32})
    return "s"
end
function cblas_prefix(::Type{ComplexF64})
    return "z"
end
function cblas_prefix(::Type{ComplexF32})
    return "c"
end

# ---------------------------------------------------------------------------
# Worker execution
# ---------------------------------------------------------------------------

function run_external_worker(candidate::String)
    th = THREADS[1]
    mode = if candidate == "julia"
        :julia
    elseif candidate == "openblas"
        :openblas
    else
        :cblas
    end
    if mode == :julia
        Threads.nthreads() >= th || error("Julia worker needs $th threads")
    elseif mode == :openblas
        BLAS.set_num_threads(th)
    else
        if candidate == "mkl"
            path = find_mkl_lib()
            path === nothing && error("MKL library not found; set JABR_MKL_LIB")
            setter_name = :MKL_Set_Num_Threads
            ENV["MKL_NUM_THREADS"] = string(th)
            ENV["OMP_NUM_THREADS"] = string(th)
        else
            path = find_blis_lib()
            path === nothing && error("BLIS library not found; set JABR_BLIS_LIB")
            setter_name = :bli_thread_set_num_threads
            ENV["OMP_NUM_THREADS"] = string(th)
            ENV["BLIS_NUM_THREADS"] = string(th)
        end
        h = Libdl.dlopen(path, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
        if candidate == "mkl"
            setter = Libdl.dlsym(h, setter_name)
            ccall(setter, Cvoid, (Cint,), Cint(th))
            try
                dyn = Libdl.dlsym(h, :MKL_Set_Dynamic)
                ccall(dyn, Cvoid, (Cint,), Cint(0))
            catch
            end
        else
            try
                init = Libdl.dlsym(h, :bli_init)
                ccall(init, Cvoid, ())
            catch
            end
            setter = Libdl.dlsym(h, setter_name)
            ccall(setter, Cvoid, (Cint,), Cint(th))
        end
        f_gemm = Dict{DataType,Ptr{Cvoid}}()
        f_syrk = Dict{DataType,Ptr{Cvoid}}()
        f_syr2k = Dict{DataType,Ptr{Cvoid}}()
        f_herk = Dict{DataType,Ptr{Cvoid}}()
        f_her2k = Dict{DataType,Ptr{Cvoid}}()
        f_symm = Dict{DataType,Ptr{Cvoid}}()
        f_hemm = Dict{DataType,Ptr{Cvoid}}()
        f_trsm = Dict{DataType,Ptr{Cvoid}}()
        f_trmm = Dict{DataType,Ptr{Cvoid}}()
        for T in TYPES
            pre = cblas_prefix(T)
            f_gemm[T] = cblas_symbol(h, pre, "gemm")
            f_syrk[T] = cblas_symbol(h, pre, "syrk")
            f_syr2k[T] = cblas_symbol(h, pre, "syr2k")
            f_symm[T] = cblas_symbol(h, pre, "symm")
            f_trsm[T] = cblas_symbol(h, pre, "trsm")
            f_trmm[T] = cblas_symbol(h, pre, "trmm")
            if T <: Complex
                f_herk[T] = cblas_symbol(h, pre, "herk")
                f_her2k[T] = cblas_symbol(h, pre, "her2k")
                f_hemm[T] = cblas_symbol(h, pre, "hemm")
            end
        end
    end

    for T in TYPES
        tp = type_tag(T)
        oneT = one(T)
        zeroT = zero(T)
        R = real(T)
        real_one = one(R)
        real_zero = zero(R)
        jws = mode == :julia ? JB.Workspace(T, th) : nothing

        function put(op::String, m::Int, n::Int, k::Int, f, resetf=nothing)
            work =
                if (
                    startswith(op, "gemm_") ||
                    startswith(op, "symm_") ||
                    startswith(op, "hemm_")
                )
                    2.0 * m * n * k
                else
                    Float64(m) * n * k
                end
            xs = time_samples(f, reps_for(work), resetf)
            emit_samples(op, tp, th, m, n, k, xs)
            return nothing
        end

        # GEMM variants
        n = 512
        A = rand_vec(T, n * n, 1)
        B = rand_vec(T, n * n, 2)
        C = zeros(T, n * n)
        if mode == :openblas
            Ao = to_col(A, n, n)
            Bo = to_col(B, n, n)
            Co = zeros(T, n, n)
        end
        variants = (
            ("gemm_nn", 'N', 'N'),
            ("gemm_nt", 'N', 'T'),
            ("gemm_tn", 'T', 'N'),
            ("gemm_tt", 'T', 'T'),
        )
        if T <: Complex
            variants = (variants..., ("gemm_nc", 'N', 'C'))
        end
        for (op, ta, tb) in variants
            if mode == :julia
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
                        transa=ta,
                        transb=tb,
                        threads=th,
                    )
            elseif mode == :openblas
                f = () -> BLAS.gemm!(ta, tb, oneT, Ao, Bo, zeroT, Co)
            else
                ta_c = if ta == 'N'
                    Cint(111)
                elseif ta == 'T'
                    Cint(112)
                else
                    Cint(113)
                end
                tb_c = if tb == 'N'
                    Cint(111)
                elseif tb == 'T'
                    Cint(112)
                else
                    Cint(113)
                end
                fp = f_gemm[T]
                f =
                    () -> cblas_gemm!(
                        fp, T, ta_c, tb_c, n, n, n, oneT, A, n, B, n, zeroT, C, n
                    )
            end
            put(op, n, n, n, f)
        end

        # SYRK / SYR2K / HERK / HER2K at 512 x 256
        n = 512
        k = 256
        A = rand_vec(T, n * k, 3)
        C = zeros(T, n * n)
        if mode == :openblas
            Ao = to_col(A, n, k)
            Co = zeros(T, n, n)
        end
        for (op, uplo) in (("syrk_lower", 'L'), ("syrk_upper", 'U'))
            if mode == :julia
                f =
                    () -> JB.syrk!(
                        jws,
                        C,
                        n,
                        A,
                        k,
                        n,
                        k,
                        oneT,
                        zeroT;
                        uplo=uplo,
                        trans='N',
                        threads=th,
                    )
            elseif mode == :openblas
                f = () -> BLAS.syrk!(uplo, 'N', oneT, Ao, zeroT, Co)
            else
                uc = uplo == 'L' ? Cint(122) : Cint(121)
                fp = f_syrk[T]
                f = () -> cblas_syrk!(fp, T, uc, Cint(111), n, k, oneT, A, k, zeroT, C, n)
            end
            put(op, n, n, k, f)
        end
        B = rand_vec(T, n * k, 5)
        C2 = zeros(T, n * n)
        if mode == :openblas
            Bo = to_col(B, n, k)
            C2o = zeros(T, n, n)
        end
        for (op, uplo) in (("syr2k_lower", 'L'), ("syr2k_upper", 'U'))
            if mode == :julia
                f =
                    () -> JB.syr2k!(
                        jws,
                        C2,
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
            elseif mode == :openblas
                f = () -> BLAS.syr2k!(uplo, 'N', oneT, Ao, Bo, zeroT, C2o)
            else
                uc = uplo == 'L' ? Cint(122) : Cint(121)
                fp = f_syr2k[T]
                f =
                    () -> cblas_syr2k!(
                        fp, T, uc, Cint(111), n, k, oneT, A, k, B, k, zeroT, C2, n
                    )
            end
            put(op, n, n, k, f)
        end
        if T <: Complex
            Ch = zeros(T, n * n)
            if mode == :openblas
                Cho = zeros(T, n, n)
            end
            if mode == :julia
                f =
                    () -> JB.herk!(
                        jws,
                        Ch,
                        n,
                        A,
                        k,
                        n,
                        k,
                        real_one,
                        real_zero;
                        uplo='L',
                        trans='N',
                        threads=th,
                    )
            elseif mode == :openblas
                f = () -> BLAS.herk!('L', 'N', real_one, Ao, real_zero, Cho)
            else
                fp = f_herk[T]
                f =
                    () -> cblas_herk!(
                        fp,
                        T,
                        Cint(122),
                        Cint(111),
                        n,
                        k,
                        real_one,
                        A,
                        k,
                        real_zero,
                        Ch,
                        n,
                    )
            end
            put("herk_lower", n, n, k, f)
            if mode == :julia
                f =
                    () -> JB.her2k!(
                        jws,
                        Ch,
                        n,
                        A,
                        k,
                        B,
                        k,
                        n,
                        k,
                        oneT,
                        real_zero;
                        uplo='U',
                        trans='N',
                        threads=th,
                    )
            elseif mode == :openblas
                f = () -> BLAS.her2k!('U', 'N', oneT, Ao, Bo, real_zero, Cho)
            else
                fp = f_her2k[T]
                f =
                    () -> cblas_her2k!(
                        fp,
                        T,
                        Cint(121),
                        Cint(111),
                        n,
                        k,
                        oneT,
                        A,
                        k,
                        B,
                        k,
                        real_zero,
                        Ch,
                        n,
                    )
            end
            put("her2k_upper", n, n, k, f)
        end

        # SYMM / HEMM left lower at 512^3
        ns = 512
        As = fill_lower!(rand_vec(T, ns * ns, 9), ns, 9)
        Bs = rand_vec(T, ns * ns, 10)
        Cs = zeros(T, ns * ns)
        if mode == :openblas
            Aso = to_col(As, ns, ns)
            Bso = to_col(Bs, ns, ns)
            Cso = zeros(T, ns, ns)
        end
        symm_cases = (("symm_left_lower", false),)
        if T <: Complex
            symm_cases = (symm_cases..., ("hemm_left_lower", true))
        end
        for (op, herm) in symm_cases
            if mode == :julia
                f = if herm
                    (
                        () -> JB.hemm!(
                            jws,
                            Cs,
                            ns,
                            As,
                            ns,
                            Bs,
                            ns,
                            ns,
                            ns,
                            oneT,
                            zeroT;
                            side='L',
                            uplo='L',
                            threads=th,
                        )
                    )
                else
                    (
                        () -> JB.symm!(
                            jws,
                            Cs,
                            ns,
                            As,
                            ns,
                            Bs,
                            ns,
                            ns,
                            ns,
                            oneT,
                            zeroT;
                            side='L',
                            uplo='L',
                            threads=th,
                        )
                    )
                end
            elseif mode == :openblas
                f = if herm
                    (() -> BLAS.hemm!('L', 'L', oneT, Aso, Bso, zeroT, Cso))
                else
                    (() -> BLAS.symm!('L', 'L', oneT, Aso, Bso, zeroT, Cso))
                end
            else
                fp = herm ? f_hemm[T] : f_symm[T]
                f =
                    () -> cblas_symm!(
                        fp,
                        T,
                        Cint(141),
                        Cint(122),
                        ns,
                        ns,
                        oneT,
                        As,
                        ns,
                        Bs,
                        ns,
                        zeroT,
                        Cs,
                        ns,
                    )
            end
            put(op, ns, ns, ns, f)
        end

        # Triangular solves / multiplies (left and right)
        nt = 512
        nrhs = 64
        At = fill_lower!(rand_vec(T, nt * nt, 11), nt, 11)
        X0 = rand_vec(T, nt * nrhs, 12)
        X = copy(X0)
        if mode == :openblas
            Ato = to_col(At, nt, nt)
            Xo = to_col(X0, nt, nrhs)
            Xo0 = copy(Xo)
        end
        for (op, uplo, tr, unit, trmm) in (
            ("trsm_lower", 'L', 'N', 'N', false),
            ("trsm_lower_t", 'L', 'T', 'N', false),
            ("trmm_left_lower", 'L', 'N', 'N', true),
        )
            if mode == :julia
                f = if trmm
                    () -> JB.trmm!(
                        jws,
                        At,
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
                        At,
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
                reset! = () -> copyto!(X, X0)
            elseif mode == :openblas
                f = if trmm
                    () -> BLAS.trmm!('L', uplo, tr, unit, oneT, Ato, Xo)
                else
                    () -> BLAS.trsm!('L', uplo, tr, unit, oneT, Ato, Xo)
                end
                reset! = () -> copyto!(Xo, Xo0)
            else
                uc = uplo == 'L' ? Cint(122) : Cint(121)
                tc = if tr == 'N'
                    Cint(111)
                elseif tr == 'T'
                    Cint(112)
                else
                    Cint(113)
                end
                dc = unit == 'U' ? Cint(132) : Cint(131)
                fp = trmm ? f_trmm[T] : f_trsm[T]
                f =
                    () -> cblas_tri!(
                        fp, T, Cint(141), uc, tc, dc, nt, nrhs, oneT, At, nt, X, nrhs
                    )
                reset! = () -> copyto!(X, X0)
            end
            put(op, nt, nt, nrhs, f, reset!)
        end
        # Right TRSM upper (A is nrhs x nrhs, X is nt x nrhs)
        Ar = fill_upper!(rand_vec(T, nrhs * nrhs, 13), nrhs, 13)
        Xr0 = rand_vec(T, nt * nrhs, 14)
        Xr = copy(Xr0)
        if mode == :julia
            f =
                () -> JB.trsm!(
                    jws,
                    Ar,
                    nrhs,
                    Xr,
                    nrhs,
                    nt,
                    nrhs,
                    oneT;
                    side='R',
                    uplo='U',
                    transa='N',
                    diag='N',
                    threads=th,
                )
            reset! = () -> copyto!(Xr, Xr0)
        elseif mode == :openblas
            Aro = to_col(Ar, nrhs, nrhs)
            Xro = to_col(Xr0, nt, nrhs)
            Xro0 = copy(Xro)
            f = () -> BLAS.trsm!('R', 'U', 'N', 'N', oneT, Aro, Xro)
            reset! = () -> copyto!(Xro, Xro0)
        else
            fp = f_trsm[T]
            f =
                () -> cblas_tri!(
                    fp,
                    T,
                    Cint(142),
                    Cint(121),
                    Cint(111),
                    Cint(131),
                    nt,
                    nrhs,
                    oneT,
                    Ar,
                    nrhs,
                    Xr,
                    nrhs,
                )
            reset! = () -> copyto!(Xr, Xr0)
        end
        put("trsm_right_upper", nt, nrhs, nrhs, f, reset!)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Parent orchestration
# ---------------------------------------------------------------------------

function record_samples!(raw::Dict{Any,Vector{Float64}}, out::String)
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
        push!(get!(raw, (op, tp, th, m, n, k), Float64[]), ms)
        count += 1
    end
    return count
end

function julia_worker_cmd(candidate::String, th::Int)
    julia = Base.julia_cmd()
    proj = dirname(Base.active_project())
    nthreads = candidate == "julia" ? th : 1
    args = String["--threads=" * string(th), "--worker=" * candidate]
    cmd = `$julia --startup-file=no --project=$proj $(@__FILE__) $(args)`
    cmd = addenv(
        cmd,
        "JULIA_NUM_THREADS" => string(nthreads),
        "JULIA_THREAD_SLEEP_THRESHOLD" => "1000",
        "JABR_BENCH_CHILD" => "1",
        "JABR_EXTERNAL_PIN" => (PIN_CORES ? "1" : "0"),
    )
    return cmd
end

function main()
    if WORKER !== nothing
        PIN_CORES && pin_to_performance_cores()
        WORKER in ("julia", "openblas", "mkl", "blis") ||
            error("unknown external worker $(WORKER)")
        run_external_worker(WORKER)
        return nothing
    end
    mkl = find_mkl_lib()
    blis = find_blis_lib()
    mkl === nothing || (ENV["JABR_MKL_LIB"] = mkl)
    blis === nothing || (ENV["JABR_BLIS_LIB"] = blis)
    zbin = zig_bench_path()
    candidates = String["julia"]
    zbin === nothing || push!(candidates, "zig")
    push!(candidates, "openblas")
    mkl === nothing || push!(candidates, "mkl")
    blis === nothing || push!(candidates, "blis")
    if mkl === nothing
        println(stderr, "warning: MKL library not found (set JABR_MKL_LIB); skipping MKL")
    end
    if blis === nothing
        println(
            stderr, "warning: BLIS library not found (set JABR_BLIS_LIB); skipping BLIS"
        )
    end
    if zbin === nothing
        println(stderr, "warning: Zig benchmark binary not found; skipping Zig")
    end
    PIN_CORES && pin_to_performance_cores()

    raw = Dict{String,Dict{Any,Vector{Float64}}}()
    for c in candidates
        raw[c] = Dict{Any,Vector{Float64}}()
    end
    for round in 1:ROUNDS
        order = isodd(round) ? candidates : reverse(candidates)
        th_order = isodd(round) ? collect(THREADS) : reverse(collect(THREADS))
        for th in th_order, c in order
            println(stderr, "round $round/$ROUNDS: running $c ($th thread(s)) ...")
            flush(stderr)
            if c == "zig"
                cmd = `$zbin --raw --threads=$th`
                out = read(cmd, String)
                n = record_samples!(raw[c], out)
            else
                cmd = julia_worker_cmd(c, th)
                out = read(cmd, String)
                n = record_samples!(raw[c], out)
            end
            println(stderr, "round $round/$ROUNDS: $c ($th thread(s)) produced $n samples")
            flush(stderr)
        end
    end

    stats = Dict{String,Dict{Any,Any}}()
    for c in candidates
        stats[c] = Dict{Any,Any}()
        for (key, xs) in raw[c]
            stats[c][key] = stats_from_samples(xs)
        end
    end

    # Canonical rows come from the Julia subset.
    jkeys = sort(
        collect(keys(stats["julia"])); by=k -> (k[3], k[2], k[1], k[4], k[5], k[6])
    )
    fmt(x) = @sprintf("%.4f", x)
    println("## External BLAS backend comparison")
    println()
    println(
        "Times are minimum milliseconds over pooled paired rounds; the summary below reports " *
        "geometric-mean time ratios (below 1.00x is faster than the reference library).",
    )
    println()
    for th in THREADS, T in TYPES
        tp = type_tag(T)
        rows = [k for k in jkeys if k[2] == tp && k[3] == th]
        isempty(rows) && continue
        println("### External comparison: $th threads $T")
        println()
        heads = String["Kernel", "Size"]
        for c in candidates
            push!(
                heads,
                if c == "julia"
                    "Julia ms"
                elseif c == "openblas"
                    "OpenBLAS ms"
                elseif c == "zig"
                    "Zig ms"
                elseif c == "mkl"
                    "MKL ms"
                else
                    "BLIS ms"
                end,
            )
        end
        println("| " * join(heads, " | ") * " |")
        println("| " * join(fill("---", length(heads)), " | ") * " |")
        for key in rows
            op, tp2, th2, m, n, k = key
            cells = String[op, size_label(op, m, n, k)]
            for c in candidates
                if haskey(stats[c], key)
                    push!(cells, fmt(stats[c][key][1]))
                else
                    push!(cells, "-")
                end
            end
            println("| " * join(cells, " | ") * " |")
        end
        println()
    end

    # Geometric-mean time ratios over all common rows.
    bases = [b for b in ("openblas", "mkl", "blis") if b in candidates]
    println("### External comparison summary (geometric mean time ratio over all rows)")
    println()
    println("| Threads | Candidate | vs OpenBLAS | vs MKL | vs BLIS | Rows |")
    println("| --- | --- | --- | --- | --- | --- |")
    for th in THREADS
        thkeys = [k for k in jkeys if k[3] == th]
        for c in candidates
            cells = String["$th", c]
            nrows = length(thkeys)
            for b in ("openblas", "mkl", "blis")
                if b in candidates
                    vals = Float64[]
                    for key in thkeys
                        if haskey(stats[c], key) &&
                            haskey(stats[b], key) &&
                            stats[b][key][1] > 0
                            push!(vals, stats[c][key][1] / stats[b][key][1])
                        end
                    end
                    if isempty(vals)
                        push!(cells, "-")
                    else
                        gm = exp(sum(log, vals) / length(vals))
                        push!(cells, @sprintf("%.2fx", gm))
                    end
                else
                    push!(cells, "-")
                end
            end
            push!(cells, string(nrows))
            println("| " * join(cells, " | ") * " |")
        end
    end
    return nothing
end

main()
