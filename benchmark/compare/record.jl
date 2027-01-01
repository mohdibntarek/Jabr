#!/usr/bin/env julia
# Record a benchmark run for this machine, ready to commit and share.
#
# Runs the BLAS-3 comparison (compare.jl) and the dense-factorization
# comparison (bench_dense_factorizations.jl) with the standard settings and
# writes everything into one run directory:
#
#   benchmark/compare/results/<machine>/<run date>-<commit>/
#       run.toml            machine (CPU, cores, caches, SIMD, OS, arch, memory),
#                           commit, commit date, toolchain versions, settings
#       blas.tsv            compare.jl --out
#       factorizations.tsv  bench_dense_factorizations.jl --out
#       tables.md           both harnesses' Markdown tables
#
# then runs summarize.jl, which rebuilds results/index.json (every run on
# every machine), results/summary.json (the docs widget; latest run per
# machine) and the README figure. Contributors commit their run directory;
# the generated files can be regenerated at any time.
#
# Usage (from the repository root; the Jabr (Zig) runner needs JABR_ZIG and a
# libjabr built with -Dtypes=f32,f64,c32,c64, see docs/benchmarking.md):
#   julia --startup-file=no benchmark/compare/record.jl \
#       [--machine=<id>] [--label="<text>"] [--threads=1,4] \
#       [--candidates=julia,zig,lapack,mkl,recfact,faer] [--quick] [--no-blas] [--no-fact]
#       [--cool=auto|off|<°C>]
#
# --machine defaults to a slug of the CPU model (e.g. intel-core-i5-1135g7);
# pass a distinct one when two machines share a CPU. --label is the name
# shown in the widget (default: the CPU model); don't put names in it.
# Nothing personally identifying is recorded: only hardware/OS facts, the
# commit and toolchain versions. Harness output is scrubbed of the home
# directory and user name, and the run is rejected if any remain (or if the
# host name appears). --quick runs tiny sizes for a smoke test.

using Dates
using Printf
using TOML

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const RESULTS = joinpath(@__DIR__, "results")

function arg(name, default)
    for a in ARGS
        startswith(a, "--$(name)=") && return a[(length(name) + 4):end]
    end
    return default
end
flag(name) = "--$(name)" in ARGS

cpu_model() = strip(Sys.cpu_info()[1].model)

# "11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz" -> "intel-core-i5-1135g7"
function machine_slug(model)
    s = lowercase(model)
    s = replace(
        s, r"\(r\)|\(tm\)|®|™" => "", r"@.*$" => "", r"\b\d+(st|nd|rd|th) gen\b" => ""
    )
    s = replace(s, r"\b(cpu|processor|with radeon graphics|\d+-core)\b" => "")
    s = replace(strip(s), r"[^a-z0-9]+" => "-")
    return strip(s, '-')
end

git(args...) = strip(read(Cmd(`git $(args)`; dir=ROOT), String))

function zig_version()
    zig = get(ENV, "JABR_ZIG", "zig")
    try
        return strip(read(`$zig version`, String))
    catch
        return ""
    end
end

# Best-effort command output ("" if the tool is missing or fails).
function capture(cmd)
    try
        return strip(read(pipeline(ignorestatus(cmd); stderr=devnull), String))
    catch
        return ""
    end
end

# Hardware and OS description (no host or user names). Uses lscpu and
# /etc/os-release on Linux, sysctl/sw_vers on macOS, CIM on Windows; fields
# that cannot be determined are left out.
function machine_info()
    info = Dict{String,Any}(
        "cpu" => cpu_model(),
        "cpu_target" => Sys.CPU_NAME,
        "hardware_threads" => Sys.CPU_THREADS,
        "memory_gb" => round(Sys.total_memory() / 2^30; digits=1),
        "os" => string(Sys.KERNEL),
        "arch" => string(Sys.ARCH),
        "word_size" => Sys.WORD_SIZE,
    )
    setnum!(key, s) =
        (m=match(r"[0-9.]+", s); m === nothing || (info[key] = parse(Float64, m.match)))
    if Sys.islinux()
        info["kernel"] = capture(`uname -r`)
        for line in eachline(IOBuffer(capture(addenv(`lscpu`, "LC_ALL" => "C"))))
            i = findfirst(':', line)
            i === nothing && continue
            k, v = strip(line[1:(i - 1)]), strip(line[(i + 1):end])
            k == "Core(s) per socket" && (info["cores_per_socket"] = parse(Int, v))
            k == "Socket(s)" && (info["sockets"] = parse(Int, v))
            k == "CPU max MHz" && setnum!("max_mhz", v)
            k == "L1d cache" && (info["l1d_cache"] = v)
            k == "L2 cache" && (info["l2_cache"] = v)
            k == "L3 cache" && (info["l3_cache"] = v)
            k == "Flags" && (info["simd"] = simd_flags(split(v)))
        end
        if isfile("/etc/os-release")
            for line in eachline("/etc/os-release")
                startswith(line, "PRETTY_NAME=") &&
                    (info["os_version"] = strip(line[13:end], '"'))
            end
        end
    elseif Sys.isapple()
        info["kernel"] = capture(`uname -r`)
        info["os_version"] = "macOS " * capture(`sw_vers -productVersion`)
        c = capture(`sysctl -n hw.physicalcpu`)
        isempty(c) || (info["physical_cores"] = parse(Int, c))
        for (key, name) in (
            ("l1d_cache", "hw.l1dcachesize"),
            ("l2_cache", "hw.l2cachesize"),
            ("l3_cache", "hw.l3cachesize"),
        )
            b = capture(`sysctl -n $name`)
            isempty(b) || b == "0" || (info[key] = "$(parse(Int, b) ÷ 1024) KiB")
        end
        f = capture(`sysctl -n machdep.cpu.features machdep.cpu.leaf7_features`)
        if Sys.ARCH === :aarch64
            (info["simd"] = ["neon"])
        else
            isempty(f) || (info["simd"] = simd_flags(split(lowercase(f))))
        end
    elseif Sys.iswindows()
        q(prop) = capture(
            `powershell -NoProfile -Command "(Get-CimInstance Win32_Processor | Measure-Object -Property $prop -Sum).Sum"`,
        )
        c = q("NumberOfCores")
        isempty(c) || (info["physical_cores"] = parse(Int, c))
        n = q("MaxClockSpeed")
        isempty(n) || setnum!("max_mhz", n)
        info["os_version"] = capture(
            `powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).Caption"`,
        )
    end
    if haskey(info, "cores_per_socket")
        info["physical_cores"] = info["cores_per_socket"] * get(info, "sockets", 1)
        delete!(info, "cores_per_socket")
    end
    filter!(kv -> !(kv[2] isa AbstractString && isempty(kv[2])), info)
    return info
end

# The SIMD extensions that matter for these kernels, from CPU feature flags.
function simd_flags(flags)
    wanted = (
        "sse4_2",
        "avx",
        "avx2",
        "fma",
        "avx512f",
        "avx512vl",
        "avx512_fp16",
        "amx_tile",
        "neon",
        "sve",
        "sve2",
    )
    have = Set(lowercase.(replace.(flags, "." => "_")))
    return [f for f in wanted if f in have || (f == "sse4_2" && "sse4.2" in have)]
end

# No personally identifying information may leave the machine: harness output
# is scrubbed of the home directory and user name, and the finished run
# directory is checked for them (and for the host name) before it is kept.
function identifiers()
    ids = String[]
    home = rstrip(homedir(), ['/', '\\'])
    length(home) > 1 && push!(ids, home)
    user = something(get(ENV, "USER", nothing), get(ENV, "USERNAME", nothing), "")
    length(user) >= 3 && push!(ids, user)
    return ids
end

function scrub(text)
    home = rstrip(homedir(), ['/', '\\'])
    length(home) > 1 && (text = replace(text, home => "~"))
    user = something(get(ENV, "USER", nothing), get(ENV, "USERNAME", nothing), "")
    length(user) >= 3 && (text = replace(text, Regex("\\b" * user * "\\b") => "<user>"))
    return text
end

# The host name is checked but cannot be scrubbed blindly (it is often a
# distribution or vendor name that legitimately appears, e.g. "fedora").
function check_private(dir, meta)
    host = lowercase(gethostname())
    public = lowercase(join(string.(values(meta)), " "))
    for f in readdir(dir; join=true)
        text = read(f, String)
        for id in identifiers()
            occursin(id, text) &&
                error("$(f) contains a personal identifier; remove it before sharing")
        end
        if length(host) >= 3 && !occursin(host, public) && occursin(host, lowercase(text))
            error("$(f) contains this machine's host name; remove it before sharing")
        end
    end
    return nothing
end

function run_logged(cmd, tables_io, title)
    println(tables_io, "## ", title, "\n")
    out = IOBuffer()
    ok = success(pipeline(cmd; stdout=out, stderr=stderr))
    text = String(take!(out))
    print(stdout, text)
    for line in split(scrub(text), '\n')
        (startswith(line, "[ Info") || startswith(line, "wrote ")) && continue
        println(tables_io, line)
    end
    ok || error("benchmark failed: $(cmd)")
    return nothing
end

function main()
    model = cpu_model()
    machine = arg("machine", machine_slug(model))
    occursin(r"^[a-z0-9][a-z0-9._-]*$", machine) ||
        error("--machine must be lowercase letters, digits, '.', '_' or '-'")
    label = arg("label", model)
    threads = arg("threads", "1,4")
    candidates = arg("candidates", "julia,zig,lapack,mkl,recfact,faer")
    quick = flag("quick")

    commit = git("rev-parse", "HEAD")
    commit_date = git("show", "-s", "--format=%cI", "HEAD")
    # Uncommitted changes outside results/ make the run not reproducible from
    # the commit alone; record that rather than refusing to run.
    dirty =
        !isempty(
            git("status", "--porcelain", "--", ".", ":(exclude)benchmark/compare/results")
        )
    run_date = string(Dates.today())
    dir = joinpath(RESULTS, machine, "$(run_date)-$(commit[1:7])")
    isdir(dir) &&
        !isempty(readdir(dir)) &&
        error("$(dir) already exists; remove it or rerun on another day/commit")
    mkpath(dir)

    julia = Base.julia_cmd()
    # Thermal cooldown before every measurement (see ../cooldown.jl).
    cool = arg("cool", "auto")
    files = Dict{String,String}()
    open(joinpath(dir, "tables.md"), "w") do io
        println(io, "# Benchmark run: $(label), $(run_date), commit $(commit[1:10])\n")
        if !flag("no-blas")
            nth = maximum(parse.(Int, split(threads, ',')))
            cmd = `$julia --startup-file=no -t$(nth) --project=$(@__DIR__) $(joinpath(@__DIR__, "compare.jl"))
                   --suite=$(quick ? "small" : "default") --threads=$(threads) --types=f64,f32
                   --out=$(joinpath(dir, "blas.tsv")) --cool=$(cool)`
            quick && (cmd = `$cmd --min-ms=5 --rounds=1`)
            run_logged(
                Cmd(cmd; dir=ROOT),
                io,
                "BLAS-3 (GFLOP/s, higher is better; reference OpenBLAS)",
            )
            files["blas"] = "blas.tsv"
        end
        if !flag("no-fact")
            sizes = quick ? "32,64" : "64,128,256,512,1024"
            cmd = `$julia --startup-file=no --project=$(ROOT) $(joinpath(ROOT, "benchmark", "bench_dense_factorizations.jl"))
                   --candidates=$(candidates) --threads=$(threads)
                   --types=Float64,Float32,ComplexF64,ComplexF32 --sizes=$(sizes)
                   --reps=$(quick ? 1 : 3) --rounds=$(quick ? 1 : 2)
                   --out=$(joinpath(dir, "factorizations.tsv")) --cool=$(cool)`
            run_logged(
                Cmd(cmd; dir=ROOT),
                io,
                "Dense factorizations (milliseconds, lower is better; reference LAPACK)",
            )
            files["fact"] = "factorizations.tsv"
        end
    end
    files["tables"] = "tables.md"

    meta = merge(
        machine_info(),
        Dict{String,Any}(
            "machine" => machine,
            "label" => label,
            "julia" => string(VERSION),
            "zig" => zig_version(),
            "rustc" => capture(`rustc --version`),
            "commit" => commit,
            "commit_date" => commit_date,
            "dirty" => dirty,
            "run_date" => run_date,
            "threads" => parse.(Int, split(threads, ',')),
            "quick" => quick,
            "cool" => cool,
            "files" => files,
        ),
    )
    filter!(kv -> !(kv[2] isa AbstractString && isempty(kv[2])), meta)
    meta = Dict{String,Any}(k => (v isa AbstractString ? scrub(v) : v) for (k, v) in meta)
    open(joinpath(dir, "run.toml"), "w") do io
        println(io, "# Written by benchmark/compare/record.jl")
        return TOML.print(io, meta; sorted=true)
    end
    check_private(dir, meta)
    println("recorded ", relpath(dir, ROOT))
    run(Cmd(`$julia --startup-file=no $(joinpath(@__DIR__, "summarize.jl"))`; dir=ROOT))
    return nothing
end

main()
