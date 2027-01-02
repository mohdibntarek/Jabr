# Dense factorization benchmark: Jabr.Julia and Jabr.Zig against LAPACK
# (LinearAlgebra's standard-library OpenBLAS) and, optionally, Intel MKL's
# LAPACK, RecursiveFactorization.jl (LU only) and faer (Rust; no LQ).
#
# Benchmarks Cholesky, pivoted LDLT (Bunch-Kaufman), LU, QR, column-pivoted QR
# and LQ on square matrices at 1 and multiple threads.  Every candidate runs in
# its own Julia worker process for each thread count (the Julia worker gets
# JULIA_NUM_THREADS=th, the Zig and LAPACK workers run single-threaded Julia
# and control threads through their own workspaces / BLAS.set_num_threads), so
# one implementation's spinning worker pool cannot steal cores from another.
#
# The extra competitors are benchmark-only dependencies: `mkl` and `recfact`
# run in the benchmark/compare environment (instantiate it once, see
# compare/compare.jl), `faer` runs compare/faer_bench's `faer_fact` binary
# (built on demand with cargo). Select candidates with --candidates=...
# (default: julia,zig,lapack). --out=file.tsv also writes every row.
# Candidates alternate per (thread count, type) group, each worker starting
# after a thermal cooldown (--cool=auto|off|<°C>, default auto; see
# cooldown.jl).
#
# Timing: one warm-up call, then the fastest of `--reps` calls. GC is disabled
# only inside each timed call; between repetitions the results are dropped and
# a full (untimed) GC.gc() frees them, so every Julia-hosted candidate (Jabr
# Julia, Jabr Zig, LAPACK, MKL, RecursiveFactorization) reuses warm output
# memory the way faer does through Rust's drop and malloc reuse, instead of
# paying first-touch page faults on fresh output arrays every repetition.
# Each timed call directly follows an untimed call, so caches and thread
# pools are warm after the collection. Every worker (faer included) runs with
# glibc's mmap threshold raised to its 32 MiB maximum and trimming off
# (GLIBC_TUNABLES, see `MALLOC_TUNABLES`): otherwise glibc hands freed large
# blocks straight back to the kernel and each repetition's output (8 MiB for
# a Float64 n = 1024 factor) page-faults in again, which cost Julia-hosted
# candidates 1.5 ms or more at that size and made memory reuse depend on the
# allocator rather than the kernel being timed.
#
# Usage:
#   julia --startup-file=no --project=. benchmark/bench_dense_factorizations.jl
#   julia --startup-file=no --project=. benchmark/bench_dense_factorizations.jl --candidates=julia,zig,lapack,mkl,recfact,faer --out=fact.tsv
#   julia --startup-file=no --project=. benchmark/bench_dense_factorizations.jl --threads=1,4 --sizes=64,128,256,512 --types=Float64,ComplexF64 --reps=3 --rounds=2
#   julia --startup-file=no --project=. benchmark/bench_dense_factorizations.jl --full

using Jabr
using Printf
using LinearAlgebra
using Libdl
include(joinpath(@__DIR__, "cooldown.jl"))

const PKG_DIR = normpath(joinpath(@__DIR__, ".."))

function parse_list(arg, default)
    for a in ARGS
        startswith(a, "--$(arg)=") || continue
        s = a[(length("--$(arg)=") + 1):end]
        parts = [strip(x) for x in split(s, ',') if !isempty(strip(x))]
        isempty(parts) && error("empty --$(arg)= list")
        return parts
    end
    return default
end

function parse_int_list(arg, default)
    vals = parse_list(arg, nothing)
    vals === nothing && return default
    return Tuple(parse(Int, v) for v in vals)
end

function parse_type_list()
    names = parse_list("types", ["Float64", "Float32", "ComplexF64", "ComplexF32"])
    out = DataType[]
    table = Dict(
        "Float64" => Float64,
        "Float32" => Float32,
        "ComplexF64" => ComplexF64,
        "ComplexF32" => ComplexF32,
        "Float16" => Float16,
        "ComplexF16" => Complex{Float16},
    )
    for n in names
        haskey(table, n) || error("unknown type $n; use one of $(join(keys(table), ", "))")
        push!(out, table[n])
    end
    return Tuple(out)
end

function parse_worker()
    for a in ARGS
        startswith(a, "--worker=") && return a[(length("--worker=") + 1):end]
    end
    return nothing
end

function dense_data(::Type{T}, n::Int, seed::Real) where {T}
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
        ) for i in 1:n, j in 1:n
    ]
end

eye_like(::Type{T}, n::Int) where {T} = T[i == j ? one(T) : zero(T) for i in 1:n, j in 1:n]

# ---------------------------------------------------------------------------
# Worker process
# ---------------------------------------------------------------------------

# Thread count of the LAPACK-like candidates. `BLAS.set_num_threads` goes
# through libblastrampoline, which does not reach MKL's own thread setting
# (MKL "1 thread" runs were measured above one core's peak), so MKL is set
# directly and both are verified.
function set_lapack_threads(candidate::String, th::Int)
    LinearAlgebra.BLAS.set_num_threads(th)
    if candidate == "mkl"
        # MKL_jll is loaded at run time (worker "mkl" only).
        lib = Libdl.dlopen(Base.invokelatest(getglobal, Main, :MKL_jll).libmkl_rt)
        ccall(Libdl.dlsym(lib, :MKL_Set_Num_Threads), Cvoid, (Cint,), th)
        got = ccall(Libdl.dlsym(lib, :MKL_Get_Max_Threads), Cint, ())
        got == th || error("MKL_Set_Num_Threads($th) left MKL at $got threads")
    else
        got = LinearAlgebra.BLAS.get_num_threads()
        got == th || error("BLAS.set_num_threads($th) left BLAS at $got threads")
    end
    return nothing
end

function worker_main(candidate::String, threads_list, types, sizes, reps::Int)
    lapack_like = candidate in ("lapack", "mkl")
    for th in threads_list
        if lapack_like
            set_lapack_threads(candidate, th)
        end
        for T in types
            tname = string(T)
            ws = if candidate == "julia"
                Jabr.JuliaBlas3.Workspace(T, th)
            elseif candidate == "zig"
                Jabr.Zig.Workspace{T}(th)
            else
                nothing
            end
            for n in sizes
                B = dense_data(T, n, 1.0)
                A_spd = B * B' + T(n) * eye_like(T, n)
                A_gen = dense_data(T, n, 2.0) + T(5) * eye_like(T, n)
                H = dense_data(T, n, 6.0)
                H = H + H' + T(0.5) * eye_like(T, n)
                A_qr = dense_data(T, n, 3.0)

                if candidate == "recfact"
                    # RecursiveFactorization.jl implements LU only, and its
                    # SIMD (LoopVectorization) kernels cover real types only;
                    # complex input falls back to generic loops.
                    thr = Val(th > 1)
                    ops = if T <: Real
                        (("lu", () -> RecursiveFactorization.lu(A_gen, Val(true), thr)),)
                    else
                        ()
                    end
                elseif lapack_like
                    ops = (
                        ("cholesky", () -> cholesky(Hermitian(A_spd))),
                        ("ldlt", () -> bunchkaufman(Hermitian(H))),
                        ("lu", () -> lu(A_gen)),
                        ("qr", () -> qr(A_qr)),
                        ("qr_pivot", () -> qr(A_qr, ColumnNorm())),
                        ("lq", () -> lq(A_qr)),
                    )
                elseif candidate == "julia"
                    A_spd_m = Jabr.ColMajorMatrix(A_spd)
                    A_gen_m = Jabr.ColMajorMatrix(A_gen)
                    H_m = Jabr.ColMajorMatrix(H)
                    A_qr_m = Jabr.ColMajorMatrix(A_qr)
                    ops = (
                        ("cholesky", () -> Jabr.cholesky(A_spd_m; threads=th, ws=ws)),
                        ("ldlt", () -> Jabr.ldlt(H_m; threads=th, ws=ws)),
                        ("lu", () -> Jabr.lu(A_gen_m; threads=th, ws=ws)),
                        ("qr", () -> Jabr.qr(A_qr_m; threads=th, ws=ws)),
                        ("qr_pivot", () -> Jabr.qr(A_qr_m; pivot=true, threads=th, ws=ws)),
                        ("lq", () -> Jabr.lq(A_qr_m; threads=th, ws=ws)),
                    )
                else # zig
                    A_spd_m = Jabr.Zig.ColMajorMatrix(A_spd)
                    A_gen_m = Jabr.Zig.ColMajorMatrix(A_gen)
                    H_m = Jabr.Zig.ColMajorMatrix(H)
                    A_qr_m = Jabr.Zig.ColMajorMatrix(A_qr)
                    ops = (
                        ("cholesky", () -> Jabr.cholesky(A_spd_m; threads=th, ws=ws)),
                        ("ldlt", () -> Jabr.ldlt(H_m; threads=th, ws=ws)),
                        ("lu", () -> Jabr.lu(A_gen_m; threads=th, ws=ws)),
                        ("qr", () -> Jabr.qr(A_qr_m; threads=th, ws=ws)),
                        ("qr_pivot", () -> Jabr.qr(A_qr_m; pivot=true, threads=th, ws=ws)),
                        ("lq", () -> Jabr.lq(A_qr_m; threads=th, ws=ws)),
                    )
                end
                for (opname, f) in ops
                    f() # warm up / compile
                    GC.gc()
                    best = Inf
                    for _ in 1:reps
                        # GC is off only inside the timed call. The previous
                        # repetition's results are dropped and collected
                        # before the next one (untimed), so freed output
                        # memory is reused warm, as Rust's drop + malloc
                        # reuse gives faer; otherwise every repetition would
                        # pay first-touch page faults on fresh output pages.
                        # An untimed call after the collection re-warms the
                        # caches and the thread pools (a full GC evicts the
                        # former and lets idle workers park), so the timed
                        # call runs back-to-back as in faer's loop.
                        f()
                        GC.enable(false)
                        t = try
                            @elapsed f()
                        finally
                            GC.enable(true)
                        end
                        best = min(best, t)
                        GC.gc()
                    end
                    @printf("ROW\t%d\t%s\t%s\t%d\t%.6f\n", th, tname, opname, n, 1e3 * best)
                    flush(stdout)
                end
            end
            if candidate == "zig"
                close(ws)
                GC.gc()
            end
        end
    end
    return nothing
end

worker = parse_worker()
if worker == "mkl"
    @eval using MKL  # forwards LinearAlgebra's BLAS/LAPACK to Intel MKL
    @eval using MKL_jll  # MKL_Set_Num_Threads (see set_lapack_threads)
elseif worker == "recfact"
    @eval using RecursiveFactorization
end
if worker !== nothing
    types = parse_type_list()
    sizes = parse_int_list("sizes", (64, 128, 256))
    reps = only(parse_int_list("reps", (3,)))
    threads_list = parse_int_list("threads", (1,))
    worker_main(worker, threads_list, types, sizes, reps)
    exit()
end

# ---------------------------------------------------------------------------
# Parent orchestrator
# ---------------------------------------------------------------------------

types = parse_type_list()
sizes = parse_int_list("sizes", "--full" in ARGS ? (128, 256, 512) : (64, 128, 256))
threads_list = parse_int_list("threads", (1, 4))
reps = only(parse_int_list("reps", (3,)))
rounds = only(parse_int_list("rounds", (2,)))
rounds >= 1 || error("--rounds must be >= 1")
candidates = Tuple(parse_list("candidates", ["julia", "zig", "lapack"]))
const KNOWN = ("julia", "zig", "lapack", "mkl", "recfact", "faer")
for c in candidates
    c in KNOWN || error("unknown candidate '$c' (known: $(join(KNOWN, ", ")))")
end
const LABELS = Dict(
    "julia" => "Jabr (Julia)",
    "zig" => "Jabr (Zig)",
    "lapack" => "LAPACK",
    "mkl" => "MKL",
    "recfact" => "RecursiveFactorization",
    "faer" => "faer",
)
const COMPARE_DIR = joinpath(@__DIR__, "compare")
out_path = let a = findfirst(x -> startswith(x, "--out="), ARGS)
    a === nothing ? nothing : ARGS[a][(length("--out=") + 1):end]
end
cool_spec = let a = findfirst(x -> startswith(x, "--cool="), ARGS)
    a === nothing ? "auto" : ARGS[a][(length("--cool=") + 1):end]
end

struct Row
    threads::Int
    candidate::String
    type::String
    op::String
    n::Int
    ms::Float64
end

function faer_binary()
    dir = joinpath(COMPARE_DIR, "faer_bench")
    bin = joinpath(dir, "target", "release", "faer_fact")
    if !isfile(bin)
        Sys.which("cargo") === nothing && error("faer: cargo not found")
        run(
            addenv(
                setenv(`cargo build --release --bin faer_fact`; dir=dir),
                "RUSTFLAGS" => "-C target-cpu=native",
            ),
        )
    end
    return bin
end

# Keep freed large blocks in the malloc heap (see the header): the largest
# mmap threshold glibc accepts on 64-bit targets, and no trimming.
const MALLOC_TUNABLES =
    "glibc.malloc.mmap_threshold=33554432:glibc.malloc.trim_threshold=4294967296"

function run_worker(candidate, threads_list, types, sizes, reps)
    args = `--threads=$(join(threads_list, ",")) --types=$(join(string.(types), ",")) --sizes=$(join(sizes, ",")) --reps=$reps`
    cmd = if candidate == "faer"
        addenv(
            `$(faer_binary()) $args`,
            "RAYON_NUM_THREADS" => string(maximum(threads_list)),
            "GLIBC_TUNABLES" => MALLOC_TUNABLES,
        )
    else
        # MKL and RecursiveFactorization live in the benchmark-only environment.
        proj = candidate in ("mkl", "recfact") ? COMPARE_DIR : PKG_DIR
        jt = candidate in ("julia", "recfact") ? string(maximum(threads_list)) : "1"
        addenv(
            `$(Base.julia_cmd()) --startup-file=no --project=$proj $(@__FILE__) --worker=$candidate $args`,
            "JULIA_NUM_THREADS" => jt,
            "GLIBC_TUNABLES" => MALLOC_TUNABLES,
            # Start-up default only; workers set the count per group.
            "MKL_NUM_THREADS" => string(maximum(threads_list)),
        )
    end
    out = read(cmd, String)
    rows = Row[]
    for line in split(out, '\n')
        startswith(line, "ROW\t") || continue
        parts = split(line, '\t')
        length(parts) == 6 || continue
        push!(
            rows,
            Row(
                parse(Int, parts[2]),
                candidate,
                parts[3],
                parts[4],
                parse(Int, parts[5]),
                parse(Float64, parts[6]),
            ),
        )
    end
    # A group can legitimately be empty (e.g. RecursiveFactorization only has
    # real LU); a candidate with no rows at all is reported after the sweep.
    return rows
end

# One worker per (round, thread count, type, candidate): candidates measure
# each group back to back, in an order that rotates per group and reverses
# per round, each after a thermal cooldown (running one candidate's whole
# sweep before the next let throttling favor whichever ran first).
cool = cool_config(cool_spec)
println("cooldown: ", cool.description)
allrows = Row[]
let gi = 0
    for round in 1:rounds, th in threads_list, T in types
        gi += 1
        base = isodd(round) ? collect(candidates) : reverse(collect(candidates))
        order = circshift(base, gi - 1)
        for cand in order
            cooldown(cool)
            append!(allrows, run_worker(cand, (th,), (T,), sizes, reps))
        end
    end
end

for cand in candidates
    any(r -> r.candidate == cand, allrows) || error("candidate $cand produced no rows")
end

oporder = ["cholesky", "ldlt", "lu", "qr", "qr_pivot", "lq"]
bykey = Dict{Tuple{Int,String,String,String,Int},Float64}()
for r in allrows
    key = (r.threads, r.candidate, r.type, r.op, r.n)
    bykey[key] = min(get(bykey, key, Inf), r.ms)
end

if out_path !== nothing
    open(out_path, "w") do io
        println(io, "lib\tthreads\ttype\top\tn\tms")
        for th in threads_list, cand in candidates, T in types, op in oporder, n in sizes
            t = get(bykey, (th, cand, string(T), op, n), NaN)
            isfinite(t) &&
                @printf(io, "%s\t%d\t%s\t%s\t%d\t%.6f\n", LABELS[cand], th, T, op, n, t)
        end
    end
    println("wrote ", out_path)
end

# Markdown: milliseconds per candidate (best in bold), then each candidate's
# geometric-mean time ratio to LAPACK.
fmt(t) = isfinite(t) ? @sprintf("%.3f", t) : "–"
for th in threads_list
    println("\n### $(th) thread(s), milliseconds (lower is better)\n")
    println("| Type | Kernel | Size | ", join((LABELS[c] for c in candidates), " | "), " |")
    println("| --- | --- | --- |", repeat(" ---: |", length(candidates)))
    for T in types, op in oporder, n in sizes
        ts = [get(bykey, (th, c, string(T), op, n), NaN) for c in candidates]
        all(isnan, ts) && continue
        best = minimum(t for t in ts if isfinite(t))
        cells = [t == best ? "**$(fmt(t))**" : fmt(t) for t in ts]
        println("| $(T) | $(op) | $(n) | ", join(cells, " | "), " |")
    end
    "lapack" in candidates || continue
    println()
    for cand in candidates
        cand == "lapack" && continue
        ratios = Float64[]
        for T in types, op in oporder, n in sizes
            t = get(bykey, (th, cand, string(T), op, n), NaN)
            l = get(bykey, (th, "lapack", string(T), op, n), NaN)
            isfinite(t) && isfinite(l) && l > 0 && push!(ratios, t / l)
        end
        isempty(ratios) && continue
        gm = exp(sum(log, ratios) / length(ratios))
        @printf(
            "%s geometric-mean time ratio to LAPACK at %d thread(s): %.2fx (%d cases)\n",
            LABELS[cand],
            th,
            gm,
            length(ratios)
        )
    end
    # Per-candidate means above cover different case sets when a library lacks
    # some operations (for example faer has no LQ). Also report every broad
    # candidate over the cases they all share with LAPACK, so the numbers are
    # directly comparable. Candidates covering under half of LAPACK's cases
    # (such as an LU-only library) are left out of the shared set.
    lapack_keys = [
        (T, op, n) for T in types, op in oporder, n in sizes if
        isfinite(get(bykey, (th, "lapack", string(T), op, n), NaN))
    ]
    covers = (c, k) -> isfinite(get(bykey, (th, c, string(k[1]), k[2], k[3]), NaN))
    broad = [
        c for c in candidates if
        c != "lapack" && count(k -> covers(c, k), lapack_keys) >= length(lapack_keys) / 2
    ]
    shared = [k for k in lapack_keys if all(c -> covers(c, k), broad)]
    if length(broad) > 1 && !isempty(shared) && length(shared) < length(lapack_keys)
        println()
        for cand in broad
            ratios = [
                get(bykey, (th, cand, string(k[1]), k[2], k[3]), NaN) /
                get(bykey, (th, "lapack", string(k[1]), k[2], k[3]), NaN) for k in shared
            ]
            gm = exp(sum(log, ratios) / length(ratios))
            @printf(
                "%s geometric-mean time ratio to LAPACK at %d thread(s), shared cases: %.2fx (%d cases)\n",
                LABELS[cand],
                th,
                gm,
                length(ratios)
            )
        end
    end
end
