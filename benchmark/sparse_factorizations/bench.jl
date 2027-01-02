#!/usr/bin/env julia
# Sparse direct factorization benchmark for Jabr's Julia and native Zig
# backends plus SuiteSparse (CHOLMOD/UMFPACK/SPQR via SparseArrays).
#
# Protocol: build the deterministic matrix once, verify a factorization and
# solve residual, run `reps` untimed factorizations, then time `samples` fresh
# factorizations (median and minimum reported in milliseconds).  Each sample
# excludes factorization release/destruction and garbage collection.
#
# Usage:
#   taskset -c 0,2,4,6 julia +1.12.6 --startup-file=no --project=. \
#     benchmark/sparse_factorizations/bench.jl \
#     --engine=jabr --threads=1,4 \
#     --cases=benchmark/sparse_factorizations/cases.tsv \
#     --out=benchmark/sparse_factorizations/results/<machine>/julia_auto.tsv
#
# `--threads` accepts a comma-separated list; each thread count runs in its own
# process with matching JULIA_NUM_THREADS/OPENBLAS_NUM_THREADS/OMP_NUM_THREADS/
# RAYON_NUM_THREADS values.
#
# Engines:
#   jabr         Jabr's pure-Julia sparse factorizations (`Jabr.cholesky`, ...)
#   zig          Native libjabr C ABI (`jabr_f64_sparse_*`; single-threaded only)
#   suitesparse  Julia SparseArrays: CHOLMOD / UMFPACK / SPQR
#
# Environment:
#   JABR_LIB     Path to libjabr shared library for the zig engine (default:
#                native/zig-out/lib/libjabr.<dlext>).

using LinearAlgebra
using Printf
using SparseArrays
using Libdl
using Jabr: Jabr

const HERE = @__DIR__
const ROOT = normpath(joinpath(HERE, "..", ".."))
include(joinpath(HERE, "matrices.jl"))

const TSV_HEADER = join(
    [
        "engine",
        "label",
        "family",
        "N",
        "rows",
        "cols",
        "nnz",
        "factor",
        "method",
        "threads",
        "ms",
        "min_ms",
        "resid",
        "nsamples",
        "status",
    ],
    '\t',
)

function parse_threads(s::String)
    vals = Int[]
    for part in split(s, ',')
        p = strip(part)
        isempty(p) && error("empty thread count in --threads=$s")
        th = tryparse(Int, p)
        (th === nothing || th < 1) &&
            error("invalid thread count '$p' in --threads=$s")
        th in vals || push!(vals, th)
    end
    isempty(vals) && error("--threads must list at least one thread count")
    return vals
end

function parse_opts()
    opts = Dict{String,String}(
        "engine" => "jabr",
        "cases" => joinpath(HERE, "cases.tsv"),
        "out" => "",
        "reps" => "2",
        "samples" => "5",
        "threads" => "1",
        "verify" => "true",
    )
    for a in ARGS
        startswith(a, "--") || error("unexpected argument: $a")
        k, v = split(a[3:end], '='; limit=2)
        haskey(opts, k) || error("unknown option --$k")
        opts[k] = v
    end
    opts["engine"] in ("jabr", "zig", "suitesparse") ||
        error("unknown --engine=$(opts["engine"]) (expected jabr|zig|suitesparse)")
    return opts
end

function _jabr_libpath()
    p = get(ENV, "JABR_LIB", "")
    isempty(p) || return p
    ext = if Sys.iswindows()
        "dll"
    elseif Sys.isapple()
        "dylib"
    else
        "so"
    end
    return joinpath(ROOT, "native", "zig-out", "lib", "libjabr.$ext")
end

mutable struct SparseCscDesc
    data::Ptr{Cvoid}
    colptr::Ptr{Csize_t}
    rowval::Ptr{Csize_t}
    rows::Csize_t
    cols::Csize_t
    nnz::Csize_t
end

struct ZigApi
    lib::Ptr{Cvoid}
    chol::Ptr{Cvoid}
    ldlt::Ptr{Cvoid}
    lu::Ptr{Cvoid}
    qr::Ptr{Cvoid}
    solve::Ptr{Cvoid}
    free::Ptr{Cvoid}
    status_string::Ptr{Cvoid}
end

function load_zig_api()
    path = _jabr_libpath()
    isfile(path) || error("libjabr not found at $path (build native/ or set JABR_LIB)")
    lib = Libdl.dlopen(path)
    return ZigApi(
        lib,
        Libdl.dlsym(lib, :jabr_f64_sparse_cholesky_factor),
        Libdl.dlsym(lib, :jabr_f64_sparse_ldlt_factor),
        Libdl.dlsym(lib, :jabr_f64_sparse_lu_factor),
        Libdl.dlsym(lib, :jabr_f64_sparse_qr_factor),
        Libdl.dlsym(lib, :jabr_f64_sparse_factor_solve),
        Libdl.dlsym(lib, :jabr_f64_sparse_factor_free),
        Libdl.dlsym(lib, :jabr_status_string),
    )
end

function jabr_input(A::SparseMatrixCSC)
    m, n = size(A)
    return Jabr.SparseMatrixCSC(m, n, copy(A.colptr), copy(A.rowval), copy(A.nzval))
end

function jabr_factor(factor::String, A, threads::Int)
    par = threads <= 1 ? :none : :auto
    if factor == "chol"
        return Jabr.cholesky(
            A; method=:auto, ordering=:amd, supernode_min=16, parallel=par, blas=:auto
        )
    elseif factor == "ldlt"
        return Jabr.ldlt(
            A; method=:auto, ordering=:amd, supernode_min=16, parallel=par, blas=:auto
        )
    elseif factor == "lu"
        return Jabr.lu(
            A;
            method=:auto,
            ordering=:amd,
            pivot=:full,
            scale=true,
            supernode_min=16,
            parallel=par,
            blas=:auto,
        )
    elseif factor == "qr"
        return Jabr.qr(A; method=:auto, ordering=:colamd, parallel=par, blas=:auto)
    end
    return error("unknown factor $factor")
end

function suitesparse_factor(factor::String, A)
    if factor == "chol"
        return cholesky(A)
    elseif factor == "ldlt"
        return ldlt(A)
    elseif factor == "lu"
        return lu(A)
    elseif factor == "qr"
        return qr(A)
    end
    return error("unknown factor $factor")
end

function _solve(A, F)
    m, n = size(A)
    b = ones(Float64, m)
    x = F \ b
    return b, Float64.(x)
end

function _resid(A, b, x)
    return norm(A * x - b) / max(norm(b), eps(Float64))
end

function _zig_status_message(api::ZigApi, st::Int)
    p = ccall(api.status_string, Cstring, (Cint,), Cint(st))
    return p == C_NULL ? "status $st" : unsafe_string(p)
end

_fmt_num(x) = isnan(x) ? "NaN" : @sprintf("%.6g", x)

function benchmark_case(case, engine::String, opts, zig::Union{Nothing,ZigApi})
    A = build_matrix(case.family, case.N)
    m, n = size(A)
    factor = case.factor
    reps = parse(Int, opts["reps"])
    samples = parse(Int, opts["samples"])
    threads = parse(Int, opts["threads"])
    verify = lowercase(opts["verify"]) == "true"
    times = Float64[]
    resid = NaN

    if engine == "jabr"
        Aj = jabr_input(A)
        make = () -> jabr_factor(factor, Aj, threads)
        release = F -> nothing
        solve = F -> _solve(A, F)
        return _run_case(A, make, release, solve, verify, reps, samples, times)
    elseif engine == "suitesparse"
        make = () -> suitesparse_factor(factor, A)
        release = F -> nothing
        solve = F -> _solve(A, F)
        return _run_case(A, make, release, solve, verify, reps, samples, times)
    end
    cp0 = Csize_t.(A.colptr .- 1)
    rv0 = Csize_t.(A.rowval .- 1)
    nz = copy(A.nzval)
    desc = SparseCscDesc(
        pointer(nz), pointer(cp0), pointer(rv0), Csize_t(m), Csize_t(n), Csize_t(length(nz))
    )
    make = function ()
        handle = Ref{Ptr{Cvoid}}(C_NULL)
        info = Ref{Csize_t}(0)
        st = if factor == "chol"
            ccall(
                zig.chol,
                Cint,
                (Ptr{Cvoid}, Cint, Ptr{Ptr{Cvoid}}, Ptr{Csize_t}),
                Ref(desc),
                Cint(1),
                handle,
                info,
            )
        elseif factor == "ldlt"
            ccall(
                zig.ldlt,
                Cint,
                (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{Csize_t}),
                Ref(desc),
                handle,
                info,
            )
        elseif factor == "lu"
            ccall(
                zig.lu,
                Cint,
                (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{Csize_t}),
                Ref(desc),
                handle,
                info,
            )
        else
            ccall(
                zig.qr,
                Cint,
                (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{Csize_t}),
                Ref(desc),
                handle,
                info,
            )
        end
        st == 0 || throw(
            ErrorException(
                "zig factorization failed: $(_zig_status_message(zig, Int(st)))"
            ),
        )
        return handle[]
    end
    release = h -> begin
        h == C_NULL || ccall(zig.free, Cvoid, (Ptr{Cvoid},), h)
        return nothing
    end
    solve =
        h -> begin
            b = ones(Float64, m)
            x = zeros(Float64, n)
            st = GC.@preserve b x begin
                ccall(
                    zig.solve,
                    Cint,
                    (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}),
                    h,
                    pointer(b),
                    pointer(x),
                )
            end
            st == 0 || throw(
                ErrorException("zig solve failed: $(_zig_status_message(zig, Int(st)))"),
            )
            return b, x
        end
    return GC.@preserve cp0 rv0 nz begin
        _run_case(A, make, release, solve, verify, reps, samples, times)
    end
end

function _run_case(A, make, release, solve, verify, reps, samples, times)
    resid = NaN
    try
        F = make()
        if verify
            b, x = solve(F)
            resid = _resid(A, b, x)
        end
        release(F)
        for _ in 1:reps
            F = make()
            release(F)
        end
        for _ in 1:samples
            GC.gc(false)
            t0 = time_ns()
            F = make()
            t1 = time_ns()
            push!(times, (t1 - t0) / 1e6)
            release(F)
        end
        sort!(times)
        med = times[cld(length(times), 2)]
        mn = minimum(times)
        return (med, mn, resid, "ok")
    catch e
        msg = replace(sprint(showerror, e), '\t' => ' ', '\n' => ' ')
        return (NaN, NaN, NaN, "error: " * msg)
    end
end

function _prime_engine(engine::String, zig::Union{Nothing,ZigApi}, opts)
    warm_opts = copy(opts)
    warm_opts["reps"] = "1"
    warm_opts["samples"] = "1"
    warm_opts["verify"] = "false"
    for factor in ("chol", "ldlt", "lu", "qr")
        c = (label="warmup", family="lap2d", N=4, factor=factor)
        benchmark_case(c, engine, warm_opts, zig)
    end
    return nothing
end

function run_worker(opts)
    engine = opts["engine"]
    threads_list = parse_threads(opts["threads"])
    length(threads_list) == 1 || error("worker expects a single thread count")
    threads = only(threads_list)
    if engine == "zig" && threads != 1
        error("native sparse C ABI factorizations are single-threaded; use --threads=1")
    end
    if engine == "jabr" && Threads.nthreads() != threads
        error(
            "Jabr sparse --threads=$threads requires JULIA_NUM_THREADS=$threads " *
            "(got $(Threads.nthreads())); pass --threads=$threads without the " *
            "worker flag to launch matching processes",
        )
    end
    if engine == "suitesparse"
        LinearAlgebra.BLAS.set_num_threads(threads)
    end
    zig = engine == "zig" ? load_zig_api() : nothing
    _prime_engine(engine, zig, opts)
    cases = read_cases(opts["cases"])
    out_io = isempty(opts["out"]) ? stdout : open(opts["out"], "w")
    try
        println(out_io, TSV_HEADER)
        flush(out_io)
        samples = parse(Int, opts["samples"])
        for c in cases
            A = build_matrix(c.family, c.N)
            m, n = size(A)
            med, mn, resid, status = benchmark_case(c, engine, opts, zig)
            println(
                out_io,
                join(
                    [
                        engine,
                        c.label,
                        c.family,
                        string(c.N),
                        string(m),
                        string(n),
                        string(nnz(A)),
                        c.factor,
                        "auto",
                        string(threads),
                        _fmt_num(med),
                        _fmt_num(mn),
                        _fmt_num(resid),
                        string(samples),
                        status,
                    ],
                    '\t',
                ),
            )
            flush(out_io)
        end
    finally
        isempty(opts["out"]) || close(out_io)
    end
    return nothing
end

function main()
    opts = parse_opts()
    engine = opts["engine"]
    threads_list = parse_threads(opts["threads"])
    if engine == "zig" && any(!=(1), threads_list)
        error("native sparse C ABI factorizations are single-threaded; use --threads=1")
    end
    if get(ENV, "JABR_SPARSE_WORKER", "") == "1"
        return run_worker(opts)
    end
    out_path = opts["out"]
    out_io = isempty(out_path) ? stdout : open(out_path, "w")
    try
        println(out_io, TSV_HEADER)
        flush(out_io)
        julia = Base.julia_cmd()
        script = abspath(@__FILE__)
        project = dirname(Base.active_project())
        for th in threads_list
            tmp = tempname() * ".tsv"
            child_args = String["--startup-file=no", "--project=$project", script]
            for k in sort!(collect(keys(opts)))
                (k == "threads" || k == "out") && continue
                push!(child_args, "--$k=$(opts[k])")
            end
            push!(child_args, "--threads=$th", "--out=$tmp")
            cmd = Cmd(vcat(julia.exec, child_args))
            env = copy(ENV)
            for key in (
                "JULIA_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "RAYON_NUM_THREADS",
            )
                env[key] = string(th)
            end
            env["JABR_SPARSE_WORKER"] = "1"
            run(setenv(cmd, env))
            try
                for line in eachline(tmp)
                    (startswith(line, "engine\t") || isempty(line)) && continue
                    println(out_io, line)
                end
            finally
                rm(tmp; force=true)
            end
            flush(out_io)
        end
    finally
        isempty(out_path) || close(out_io)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
