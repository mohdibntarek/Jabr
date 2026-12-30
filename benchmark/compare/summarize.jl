#!/usr/bin/env julia
# Summarize recorded benchmark runs for the docs widget and the README figure.
#
# Every run lives in results/<machine>/<run date>-<commit>/ with a run.toml
# (machine, commit, commit date, versions; written by record.jl) next to its
# blas.tsv (compare.jl --out) and factorizations.tsv
# (bench_dense_factorizations.jl --out). This script scans them all and writes:
#   index.json          every run on every machine: metadata and file paths
#   summary.json        for the latest full run of each machine, the speed of
#                       every library relative to the reference (OpenBLAS for
#                       BLAS-3, LAPACK for factorizations), per case
#                       (consumed by the widget on the docs Benchmarking page)
#   summary-light.svg,  the README figure for the latest run: per-library
#   summary-dark.svg    geometric-mean GEMM speed relative to OpenBLAS at
#                       1 and 4 threads
#
# Usage (stdlib only):
#   julia --startup-file=no benchmark/compare/summarize.jl
# The latest run (by run date, then commit date) is the README figure and the
# widget's default machine. Runs recorded with --quick are listed in
# index.json but never summarized.

using Printf
using Dates
using TOML

const RESULTS = joinpath(@__DIR__, "results")
# Reference library per suite: speeds are relative to it on the same case.
const BASELINE = Dict("blas" => "OpenBLAS", "fact" => "LAPACK")
const SUBJECTS = ("Jabr (Julia)", "Jabr (Zig)")
const TYPENAMES = Dict(
    "f64" => "Float64", "f32" => "Float32", "c64" => "ComplexF64", "c32" => "ComplexF32"
)

# Every run.toml under results/<machine>/<run>/, oldest first per machine.
function find_runs()
    runs = Dict{String,Any}[]
    for m in sort(readdir(RESULTS)),
        r in (isdir(joinpath(RESULTS, m)) ? sort(readdir(joinpath(RESULTS, m))) : String[])

        f = joinpath(RESULTS, m, r, "run.toml")
        isfile(f) || continue
        meta = TOML.parsefile(f)
        meta["dir"] = "$(m)/$(r)"
        get(meta, "machine", m) == m ||
            error("$(f): machine $(meta["machine"]) does not match its directory $(m)")
        meta["machine"] = m
        push!(runs, meta)
    end
    return sort(runs; by=r -> (r["machine"], r["run_date"], r["commit_date"]))
end

short(commit) = first(commit, 7)

function read_tsv(path)
    lines = filter(!isempty, readlines(path))
    header = split(lines[1], '\t')
    return [Dict(zip(header, split(l, '\t'))) for l in lines[2:end]]
end

# One comparable case: library, threads, element type, kernel, size label, and
# speed relative to the suite's reference on the same case (> 1 = faster).
struct Point
    lib::String
    threads::Int
    type::String
    op::String
    size::String
    speed::Float64
end

function blas_points(path)
    BASE = BASELINE["blas"]
    rows = read_tsv(path)
    key(r) = (r["op"], r["type"], r["threads"], r["m"], r["n"], r["k"])
    base = Dict(key(r) => parse(Float64, r["gflops"]) for r in rows if r["lib"] == BASE)
    pts = Point[]
    for r in rows
        r["lib"] == BASE && continue
        b = get(base, key(r), NaN)
        g = parse(Float64, r["gflops"])
        (isfinite(b) && b > 0 && g > 0) || continue
        m, n, k = r["m"], r["n"], r["k"]
        sz = if m == n == k
            "$(m)³"
        else
            (r["op"] in ("trsm_lower", "trsm_upper") ? "$(m)×$(n)" : "$(m)×$(n)×$(k)")
        end
        T = get(TYPENAMES, r["type"], r["type"])
        push!(pts, Point(r["lib"], parse(Int, r["threads"]), T, r["op"], sz, g / b))
    end
    return pts
end

function fact_points(path)
    BASE = BASELINE["fact"]
    rows = read_tsv(path)
    key(r) = (r["op"], r["type"], r["threads"], r["n"])
    base = Dict(key(r) => parse(Float64, r["ms"]) for r in rows if r["lib"] == BASE)
    pts = Point[]
    for r in rows
        r["lib"] == BASE && continue
        b = get(base, key(r), NaN)
        t = parse(Float64, r["ms"])
        (isfinite(b) && b > 0 && t > 0) || continue
        push!(
            pts,
            Point(r["lib"], parse(Int, r["threads"]), r["type"], r["op"], r["n"], b / t),
        )
    end
    return pts
end

geomean(xs) = exp(sum(log, xs) / length(xs))

# Per-library geometric mean over every case it shares with the reference.
function headline(pts, threads)
    libs = unique(p.lib for p in pts if p.threads == threads)
    out = [
        (
            lib,
            geomean([p.speed for p in pts if p.lib == lib && p.threads == threads]),
            count(p -> p.lib == lib && p.threads == threads, pts),
        ) for lib in libs
    ]
    return sort(out; by=x -> -x[2])
end

# Libraries that only run part of a suite: marked † in the figure and widget,
# so a high average over a few favourable cases is not read as a like-for-like
# ranking.
const SCOPE = Dict(
    "blas" => Dict(
        "Octavian" => "gemm only",
        "Tullio" => "gemm only",
        "oneDNN" => "Float32 gemm only",
        "XNNPACK" => "Float32 gemm only",
        "StaticArrays" => "small gemm only",
    ),
    "fact" =>
        Dict("RecursiveFactorization" => "LU only, real types only", "faer" => "no LQ"),
)

# Partial coverage specific to the GEMM-only README figure.
const FIGURE_SCOPE = Dict(
    "oneDNN" => "Float32 only",
    "XNNPACK" => "Float32 only",
    "StaticArrays" => "small sizes only",
)

# ---------------------------------------------------------------------------
# JSON (hand-written: stdlib only)
# ---------------------------------------------------------------------------

jstr(s) = "\"" * replace(string(s), "\\" => "\\\\", "\"" => "\\\"") * "\""
jarr(xs) = "[" * join(xs, ",") * "]"

function suite_json(suite, title, unit, pts)
    libs = unique(p.lib for p in pts)
    types = unique(p.type for p in pts)
    ops = unique(p.op for p in pts)
    threads = sort(unique(p.threads for p in pts))
    li = Dict(l => i - 1 for (i, l) in enumerate(libs))
    ti = Dict(t => i - 1 for (i, t) in enumerate(types))
    oi = Dict(o => i - 1 for (i, o) in enumerate(ops))
    rows = [
        jarr([
            li[p.lib],
            p.threads,
            ti[p.type],
            oi[p.op],
            jstr(p.size),
            @sprintf("%.4g", p.speed),
        ]) for p in pts
    ]
    return "{" *
           join(
               [
                   "\"title\":" * jstr(title),
                   "\"baseline\":" * jstr(BASELINE[suite]),
                   "\"unit\":" * jstr(unit),
                   "\"libs\":" * jarr(jstr.(libs)),
                   "\"types\":" * jarr(jstr.(types)),
                   "\"ops\":" * jarr(jstr.(ops)),
                   "\"threads\":" * jarr(threads),
                   "\"scope\":{" *
                   join(
                       [
                           jstr(k) * ":" * jstr(v) for
                           (k, v) in sort(collect(SCOPE[suite])) if k in libs
                       ],
                       ",",
                   ) *
                   "}",
                   "\"rows\":" * jarr(rows),
               ],
               ",",
           ) *
           "}"
end

# ---------------------------------------------------------------------------
# SVG (README): GEMM-only panels of ranked bars on one shared log2 axis
# ---------------------------------------------------------------------------

# Fixed colour per library (follows the library, never its rank). Jabr uses the
# Julia and Zig brand colours; the rest are spread for mutual contrast. Bars
# are always labelled with the library name, so colour is never the only cue.
const LIBCOLORS = Dict(
    "Jabr (Julia)" => "#9558B2",  # Julia purple
    "Jabr (Zig)" => "#F7A41D",    # Zig orange
    "BLIS" => "#e53935",
    "MKL" => "#0071c5",
    "BLASFEO" => "#2ca02c",
    "faer" => "#17becf",
    "Octavian" => "#f48fb1",
    "Tullio" => "#a0e85b",
    "StaticArrays" => "#a1887f",
    "oneDNN" => "#6d4c41",
    "XNNPACK" => "#c7c7c7",
    "libxsmm" => "#00897b",
    "RecursiveFactorization" => "#81c784",
)
function libcolor(lib, theme)
    return theme == "light" && lib == "XNNPACK" ? "#9e9e9e" : get(LIBCOLORS, lib, "#8b949e")
end

const THEMES = Dict(
    "light" =>
        (surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2"),
    "dark" =>
        (surface="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#30363d", axis="#474747"),
)

xml(s) = replace(string(s), "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
fmtx(r) = r >= 10 ? @sprintf("%.0f×", r) : @sprintf("%.2f×", r)

function svg(panels, theme, meta)
    c = THEMES[theme]
    W = 880
    pad = 24
    colw = (W - 3 * pad) ÷ 2
    labelw = 150
    valw = 78
    rowh = 20
    # Separate log2 domain and ticks per panel, computed from that panel's data.
    function panel_axis(hs)
        vals = Float64[s for (_, s, _) in hs]
        push!(vals, 1.0)
        logs = log2.(max.(vals, 1e-12))
        lo0, hi0 = extrema(logs)
        span = max(hi0 - lo0, 0.08)
        pad = max(0.12 * span, 0.02)
        lo, hi = lo0 - pad, hi0 + pad
        raw = (hi - lo) / 5
        steps = (0.05, 0.1, 0.2, 0.25, 0.5, 1.0)
        step = last(steps)
        for st in steps
            if st >= raw
                step = st
                break
            end
        end
        ticks = [k * step for k in ceil(Int, lo / step):floor(Int, hi / step)]
        isempty(ticks) && (ticks = [0.0])
        return lo, hi, ticks
    end
    plotw = colw - labelw - valw
    xof(r, x0, lo, hi) =
        x0 + labelw + plotw * (clamp(log2(r), lo, hi) - lo) / (hi - lo)
    io = IOBuffer()
    prow(i) = maximum(
        length(panels[j][3]) for j in (2i - 1):min(2i, length(panels))
    )
    ph(i) = 34 + rowh * prow(i) + 26
    top = 88
    npanel_rows = cld(length(panels), 2)
    H = top + sum(ph(i) for i in 1:npanel_rows) + 60
    font = "system-ui,-apple-system,'Segoe UI',sans-serif"
    print(
        io,
        """<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" viewBox="0 0 $W $H" font-family="$font" role="img" aria-labelledby="t d">
<title id="t">Jabr GEMM benchmark summary: speed relative to OpenBLAS</title>
<desc id="d">Geometric-mean GEMM speed of each library relative to OpenBLAS (1× = same speed, right = faster), at 1 and 4 threads with each panel on its own log scale. $(xml(meta))</desc>
<rect width="$W" height="$H" rx="8" fill="$(c.surface)"/>
<text x="$pad" y="30" font-size="17" font-weight="600" fill="$(c.ink)">GEMM speed relative to OpenBLAS (geometric mean over the cases each library runs)</text>
<text x="$pad" y="50" font-size="12" fill="$(c.ink2)">GEMM NN/NT only; each panel has its own log scale. Right of 1× = faster.</text>
<text x="$pad" y="68" font-size="12" fill="$(c.ink2)">$(xml(meta))</text>
""",
    )
    y = top
    for row in 1:npanel_rows
        for col in 1:2
            idx = 2 * (row - 1) + col
            idx > length(panels) && break
            title, suite, hs = panels[idx]
            lo, hi, ticks = panel_axis(hs)
            x0 = pad + (col - 1) * (colw + pad)
            print(
                io,
                """<text x="$x0" y="$(y + 14)" font-size="13" font-weight="600" fill="$(c.ink)">$(xml(title))</text>\n""",
            )
            gy0 = y + 26
            gy1 = gy0 + rowh * prow(row)
            for e in ticks
                gx = xof(2.0^e, x0, lo, hi)
                stroke = abs(e) < 1e-9 ? c.axis : c.grid
                print(
                    io,
                    """<line x1="$gx" y1="$gy0" x2="$gx" y2="$gy1" stroke="$stroke" stroke-width="1"/>\n""",
                )
                lbl = fmtx(2.0^e)
                print(
                    io,
                    """<text x="$gx" y="$(gy1 + 14)" font-size="10" text-anchor="middle" fill="$(c.ink2)">$lbl</text>\n""",
                )
            end
            for (i, (lib, s, n)) in enumerate(hs)
                cy = gy0 + rowh * (i - 1)
                fill = libcolor(lib, theme)
                weight = lib in SUBJECTS ? "600" : "400"
                a, b = minmax(xof(1.0, x0, lo, hi), xof(s, x0, lo, hi))
                w = max(b - a, 1.0)
                scope = get(FIGURE_SCOPE, lib, "")
                dagger = isempty(scope) ? "" : "†"
                note = isempty(scope) ? "" : " ($(scope))"
                print(
                    io,
                    """<g><title>$(xml(lib)): $(fmtx(s)) OpenBLAS speed over $n GEMM cases$(xml(note))</title>""",
                )
                print(
                    io,
                    """<text x="$(x0 + labelw - 8)" y="$(cy + 14)" font-size="12" text-anchor="end" font-weight="$weight" fill="$(c.ink)">$(xml(lib))$dagger</text>""",
                )
                print(
                    io,
                    """<rect x="$a" y="$(cy + 4)" width="$w" height="$(rowh - 8)" rx="3" fill="$fill"/>""",
                )
                print(
                    io,
                    """<text x="$(x0 + colw)" y="$(cy + 14)" font-size="11" text-anchor="end" fill="$(c.ink2)">$(fmtx(s)) · $n</text></g>\n""",
                )
            end
        end
        y += ph(row)
    end
    shown = Set(lib for (_, _, hs) in panels for (lib, _, _) in hs)
    notes = ["$(lib): $(v)" for (lib, v) in sort(collect(FIGURE_SCOPE)) if lib in shown]
    if !isempty(notes)
        print(
            io,
            """<text x="$pad" y="$(H - 50)" font-size="11" fill="$(c.ink2)">† GEMM, partial coverage (averaged over its own cases): $(xml(join(notes, "; "))).</text>\n""",
        )
    end
    print(
        io,
        """<text x="$pad" y="$(H - 14)" font-size="11" fill="$(c.ink2)">Value · number of GEMM cases. Per-kernel breakdown: Benchmarking page of the Jabr docs.</text>
</svg>
""",
    )
    return String(take!(io))
end

jval(x::Bool) = x ? "true" : "false"
jval(x::Integer) = string(x)
jval(x::AbstractFloat) = @sprintf("%.4g", x)
jval(x::AbstractString) = jstr(x)
jval(x::AbstractVector) = jarr(jval.(x))
function jval(x::AbstractDict)
    return "{" *
           join([jstr(k) * ":" * jval(x[k]) for k in sort(collect(keys(x)))], ",") *
           "}"
end

const META_KEYS = (
    "machine",
    "label",
    "cpu",
    "cpu_target",
    "physical_cores",
    "hardware_threads",
    "sockets",
    "max_mhz",
    "l1d_cache",
    "l2_cache",
    "l3_cache",
    "simd",
    "memory_gb",
    "os",
    "os_version",
    "kernel",
    "arch",
    "word_size",
    "julia",
    "zig",
    "rustc",
    "commit",
    "commit_date",
    "dirty",
    "run_date",
    "threads",
    "quick",
    "notes",
)
meta_json(r) = join([jstr(k) * ":" * jval(r[k]) for k in META_KEYS if haskey(r, k)], ",")

function main()
    runs = find_runs()
    isempty(runs) && error("no runs (run.toml) under $(RESULTS)")
    files(r) = get(r, "files", Dict{String,Any}())

    # index.json: every run, grouped by machine.
    machines = unique(r["machine"] for r in runs)
    index =
        "{\"machines\":{" *
        join(
            [
                jstr(m) *
                ":[" *
                join(
                    [
                        "{" *
                        meta_json(r) *
                        ",\"dir\":" *
                        jstr(r["dir"]) *
                        ",\"files\":" *
                        jval(Dict(k => "$(r["dir"])/$(v)" for (k, v) in files(r))) *
                        "}" for r in runs if r["machine"] == m
                    ],
                    ",",
                ) *
                "]" for m in machines
            ],
            ",",
        ) *
        "}}\n"
    write(joinpath(RESULTS, "index.json"), index)

    # Latest non-quick run per machine, per suite (a machine may have run
    # only one suite in its latest run).
    latest = Dict{String,Any}[]
    for m in machines
        full = [r for r in runs if r["machine"] == m && !get(r, "quick", false)]
        isempty(full) && continue
        push!(latest, last(full))
    end
    isempty(latest) && error("no full (non --quick) runs to summarize")
    sort!(latest; by=r -> (r["run_date"], r["commit_date"]), rev=true)
    entries = String[]
    points = Dict{String,Any}()
    for r in latest
        f = files(r)
        dir = joinpath(RESULTS, r["dir"])
        bp = haskey(f, "blas") ? blas_points(joinpath(dir, f["blas"])) : Point[]
        fp = haskey(f, "fact") ? fact_points(joinpath(dir, f["fact"])) : Point[]
        points[r["machine"]] = (bp, fp)
        suites = String[]
        isempty(bp) ||
            push!(suites, "\"blas\":" * suite_json("blas", "BLAS-3", "GFLOP/s", bp))
        isempty(fp) || push!(
            suites, "\"fact\":" * suite_json("fact", "Dense factorizations", "ms", fp)
        )
        push!(entries, "{" * meta_json(r) * ",\"suites\":{" * join(suites, ",") * "}}")
    end
    readme = first(latest)["machine"]
    json =
        "{" *
        join(
            [
                "\"subjects\":" * jarr(jstr.(SUBJECTS)),
                "\"colors\":" * jval(LIBCOLORS),
                "\"default\":" * jstr(readme),
                "\"machines\":[" * join(entries, ",") * "]",
            ],
            ",",
        ) *
        "}\n"
    write(joinpath(RESULTS, "summary.json"), json)

    r = only(x for x in latest if x["machine"] == readme)
    bp, fp = points[readme]
    meta = "$(r["label"]); commit $(short(r["commit"])) of $(first(r["commit_date"], 10))$(get(r, "dirty", false) ? " (+ local changes)" : ""), run $(r["run_date"])."
    gemm_bp = [p for p in bp if p.op in ("gemm_nn", "gemm_nt")]
    panels = [
        ("GEMM vs OpenBLAS, 1 thread", "blas", headline(gemm_bp, 1)),
        ("GEMM vs OpenBLAS, 4 threads", "blas", headline(gemm_bp, 4)),
    ]
    for theme in ("light", "dark")
        write(joinpath(RESULTS, "summary-$(theme).svg"), svg(panels, theme, meta))
    end
    println("latest run (README figure, widget default): ", first(latest)["dir"])
    for (title, _, hs) in panels
        println(title)
        for (lib, s, n) in hs
            @printf("  %-24s %6.2f×  (%d cases)\n", lib, s, n)
        end
    end
    println(
        "$(length(runs)) run(s) on $(length(machines)) machine(s); wrote index.json, summary.json, summary-light.svg, summary-dark.svg in ",
        RESULTS,
    )
    return nothing
end

main()
