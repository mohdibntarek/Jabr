#!/usr/bin/env julia
# Symmetric sparse Cholesky/LDLT benchmark against the SMF C API through the
# `smf_wrap.c` shim (see README.md for building libsmf_wrap.so).
#
# Usage:
#   SMF_WRAP=/path/to/libsmf_wrap.so \
#     taskset -c 0,2,4,6 \
#     julia +1.12.6 --startup-file=no --project=. \
#     benchmark/sparse_factorizations/bench_smf.jl --threads=1,4 \
#     --cases=benchmark/sparse_factorizations/cases.tsv \
#     --out=benchmark/sparse_factorizations/results/<machine>/smf.tsv
#
# `--threads` accepts a comma-separated list; each thread count runs in its own
# process with matching OPENBLAS_NUM_THREADS/OMP_NUM_THREADS/RAYON_NUM_THREADS
# values and passes that count to the SMF C API.

using LinearAlgebra
using Printf
using SparseArrays
using Libdl

const HERE = @__DIR__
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
        "cases" => joinpath(HERE, "cases.tsv"),
        "out" => "",
        "samples" => "5",
        "threads" => "1",
        "ordering" => "0",
        "scaling" => "3",
        "pivoting" => "0",
        "verify" => "true",
    )
    for a in ARGS
        startswith(a, "--") || error("unexpected argument: $a")
        k, v = split(a[3:end], '='; limit=2)
        haskey(opts, k) || error("unknown option --$k")
        opts[k] = v
    end
    return opts
end

# Symmetric lower-triangular CSC with 0-based Int32 indices and explicit
# diagonal entries.
function lower_csc(A::SparseMatrixCSC)
    n, m = size(A)
    n == m || error("lower_csc requires a square matrix")
    rows = rowvals(A)
    vals = nonzeros(A)
    cp = Vector{Int32}(undef, n + 1)
    ri = Int32[]
    vv = Float64[]
    sizehint!(ri, nnz(A) + n)
    sizehint!(vv, nnz(A) + n)
    for j in 1:n
        cp[j] = Int32(length(ri))
        rng = nzrange(A, j)
        diag_val = 0.0
        have_diag = false
        for k in rng
            if rows[k] == j
                have_diag = true
                diag_val = vals[k]
                break
            end
        end
        inserted = false
        for k in rng
            i = rows[k]
            i < j && continue
            if i == j
                push!(ri, Int32(i - 1))
                push!(vv, vals[k])
                inserted = true
            elseif !inserted && !have_diag
                push!(ri, Int32(j - 1))
                push!(vv, 0.0)
                push!(ri, Int32(i - 1))
                push!(vv, vals[k])
                inserted = true
            else
                push!(ri, Int32(i - 1))
                push!(vv, vals[k])
            end
        end
        if !inserted
            push!(ri, Int32(j - 1))
            push!(vv, have_diag ? diag_val : 0.0)
        end
    end
    cp[n + 1] = Int32(length(ri))
    return cp, ri, vv
end

function _fmt_num(x)
    return isnan(x) ? "NaN" : @sprintf("%.6g", x)
end

function run_worker(opts)
    threads_list = parse_threads(opts["threads"])
    length(threads_list) == 1 || error("worker expects a single thread count")
    threads = only(threads_list)
    wrap_path = get(ENV, "SMF_WRAP", get(ENV, "JABR_SMF_WRAP", ""))
    isempty(wrap_path) && error("set SMF_WRAP to libsmf_wrap.so")
    smfw = Libdl.dlopen(wrap_path, Libdl.RTLD_GLOBAL)
    smf_create = Libdl.dlsym(smfw, :smfw_create)
    smf_analyse = Libdl.dlsym(smfw, :smfw_analyse)
    smf_factor = Libdl.dlsym(smfw, :smfw_factor)
    smf_solve = Libdl.dlsym(smfw, :smfw_solve)
    smf_free = Libdl.dlsym(smfw, :smfw_free)
    smf_version = Libdl.dlsym(smfw, :smfw_version)
    smf_blas = Libdl.dlsym(smfw, :smfw_blas_backend)

    ordering = parse(Int, opts["ordering"])
    scaling = parse(Int, opts["scaling"])
    pivoting = parse(Int, opts["pivoting"])
    samples = parse(Int, opts["samples"])
    verify = lowercase(opts["verify"]) == "true"
    cases = read_cases(opts["cases"])
    out_path = opts["out"]
    out = isempty(out_path) ? stdout : open(out_path, "w")
    try
        println(out, TSV_HEADER)
        println(
            out,
            "# smf_version=",
            unsafe_string(ccall(smf_version, Cstring, ())),
            " blas=",
            unsafe_string(ccall(smf_blas, Cstring, ())),
            " threads=",
            threads,
            " ordering=",
            ordering,
            " scaling=",
            scaling,
            " pivoting=",
            pivoting,
            " julia_nthreads=",
            Threads.nthreads(),
        )
        flush(out)
        for c in cases
            A = build_matrix(c.family, c.N)
            m, n = size(A)
            if !(c.factor in ("chol", "ldlt"))
                println(
                    out,
                    join(
                        [
                            "smf",
                            c.label,
                            c.family,
                            string(c.N),
                            string(m),
                            string(n),
                            string(nnz(A)),
                            c.factor,
                            "unsupported",
                            string(threads),
                            "NaN",
                            "NaN",
                            "NaN",
                            string(samples),
                            "unsupported factor",
                        ],
                        '\t',
                    ),
                )
                flush(out)
                continue
            end
            cp, ri, vv = lower_csc(A)
            mtype = c.factor == "chol" ? 0 : 1
            times = Float64[]
            resid = NaN
            status = "ok"
            try
                function one_factor(a_vals)
                    sref = Ref{Ptr{Cvoid}}(C_NULL)
                    rc0 = ccall(smf_create, Cint, (Ptr{Ptr{Cvoid}},), sref)
                    rc0 == 0 || error("smf_create returned $rc0")
                    s = sref[]
                    info = zeros(Int32, 12)
                    t0 = time_ns()
                    rc1 = ccall(
                        smf_analyse,
                        Cint,
                        (
                            Ptr{Cvoid},
                            Cint,
                            Ptr{Int32},
                            Ptr{Int32},
                            Ptr{Cdouble},
                            Cint,
                            Cint,
                            Cint,
                            Cint,
                            Cint,
                            Ptr{Int32},
                        ),
                        s,
                        Cint(n),
                        cp,
                        ri,
                        a_vals,
                        Cint(threads),
                        Cint(ordering),
                        Cint(scaling),
                        Cint(pivoting),
                        Cint(0),
                        info,
                    )
                    rc2 = if rc1 == 0
                        ccall(
                            smf_factor,
                            Cint,
                            (
                                Ptr{Cvoid},
                                Cint,
                                Ptr{Cdouble},
                                Cint,
                                Cint,
                                Cint,
                                Cint,
                                Cint,
                                Ptr{Int32},
                            ),
                            s,
                            Cint(mtype),
                            a_vals,
                            Cint(threads),
                            Cint(ordering),
                            Cint(scaling),
                            Cint(pivoting),
                            Cint(0),
                            info,
                        )
                    else
                        rc1
                    end
                    dt = (time_ns() - t0) / 1e6
                    return s, dt, rc1, rc2, info
                end

                # Verification pass with solve residual.
                s, _, rc1, rc2, _ = one_factor(copy(vv))
                if rc1 != 0 || rc2 != 0
                    ccall(smf_free, Cvoid, (Ptr{Cvoid},), s)
                    error("smf factor failed rc_analyse=$rc1 rc_factor=$rc2")
                end
                if verify
                    b = ones(Float64, n)
                    rhs = copy(b)
                    rc3 = ccall(
                        smf_solve,
                        Cint,
                        (Ptr{Cvoid}, Ptr{Cdouble}, Cint, Cint, Cint, Cint, Cint, Cint),
                        s,
                        rhs,
                        Cint(n),
                        Cint(threads),
                        Cint(ordering),
                        Cint(scaling),
                        Cint(pivoting),
                        Cint(0),
                    )
                    if rc3 != 0
                        ccall(smf_free, Cvoid, (Ptr{Cvoid},), s)
                        error("smf solve failed rc=$rc3")
                    end
                    resid = norm(A * rhs - b) / norm(b)
                end
                ccall(smf_free, Cvoid, (Ptr{Cvoid},), s)

                # One warmup, then timed samples with a fresh session each call.
                s, _, rc1, rc2, _ = one_factor(copy(vv))
                ccall(smf_free, Cvoid, (Ptr{Cvoid},), s)
                if rc1 != 0 || rc2 != 0
                    error("smf warmup failed rc_analyse=$rc1 rc_factor=$rc2")
                end
                for _ in 1:samples
                    s, dt, rc1, rc2, _ = one_factor(copy(vv))
                    ccall(smf_free, Cvoid, (Ptr{Cvoid},), s)
                    if rc1 != 0 || rc2 != 0
                        error("smf sample failed rc_analyse=$rc1 rc_factor=$rc2")
                    end
                    push!(times, dt)
                end
                sort!(times)
            catch e
                status = "error: " * replace(sprint(showerror, e), '\t' => ' ', '\n' => ' ')
            end
            med = isempty(times) ? NaN : times[cld(length(times), 2)]
            mn = isempty(times) ? NaN : minimum(times)
            println(
                out,
                join(
                    [
                        "smf",
                        c.label,
                        c.family,
                        string(c.N),
                        string(m),
                        string(n),
                        string(nnz(A)),
                        c.factor,
                        "smf_auto",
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
            flush(out)
        end
    finally
        isempty(out_path) || close(out)
    end
    return nothing
end

function main()
    opts = parse_opts()
    parse_threads(opts["threads"])
    if get(ENV, "JABR_SMF_WORKER", "") == "1"
        return run_worker(opts)
    end
    out_path = opts["out"]
    out = isempty(out_path) ? stdout : open(out_path, "w")
    try
        println(out, TSV_HEADER)
        flush(out)
        julia = Base.julia_cmd()
        script = abspath(@__FILE__)
        project = dirname(Base.active_project())
        for th in parse_threads(opts["threads"])
            tmp = tempname() * ".tsv"
            child_args = String["--startup-file=no", "--project=$project", script]
            for k in sort!(collect(keys(opts)))
                (k == "threads" || k == "out") && continue
                push!(child_args, "--$k=$(opts[k])")
            end
            push!(child_args, "--threads=$th", "--out=$tmp")
            cmd = Cmd(vcat(julia.exec, child_args))
            env = copy(ENV)
            env["JULIA_NUM_THREADS"] = "1"
            for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS")
                env[key] = string(th)
            end
            env["JABR_SMF_WORKER"] = "1"
            run(setenv(cmd, env))
            try
                for line in eachline(tmp)
                    (startswith(line, "engine\t") || isempty(line)) && continue
                    println(out, line)
                end
            finally
                rm(tmp; force=true)
            end
            flush(out)
        end
    finally
        isempty(out_path) || close(out)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
