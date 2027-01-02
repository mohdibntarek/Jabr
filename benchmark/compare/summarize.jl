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
#   README figures, one per operation (light and dark), each showing the
#   latest runs of the two most recently recorded machines side by side on a
#   shared log scale (per-library geometric-mean speed):
#   summary-*.svg          Float64 GEMM relative to OpenBLAS, 4 threads
#   cholesky-*.svg         Float64 dense Cholesky relative to LAPACK, 4 threads
#   sparse-cholesky-*.svg  Float64 sparse Cholesky relative to SuiteSparse
#                          (CHOLMOD), 1 thread, for the two most recently
#                          recorded machines with sparse results; multi-thread
#                          points are included in the interactive widget
#
# Sparse factorization results (../sparse_factorizations/results/<machine>/)
# are folded in as the "sparse" suite of the machine named in each run.toml.
#
# Usage (stdlib only):
#   julia --startup-file=no benchmark/compare/summarize.jl
# The latest run (by run date, then commit date) is the widget's default
# machine. Runs recorded with --quick are listed in
# index.json but never summarized.

using Printf
using Dates
using TOML

const RESULTS = joinpath(@__DIR__, "results")
# Reference library per suite: speeds are relative to it on the same case.
const BASELINE = Dict("blas" => "OpenBLAS", "fact" => "LAPACK", "sparse" => "SuiteSparse")
const SPARSE_RESULTS = joinpath(@__DIR__, "..", "sparse_factorizations", "results")
# Engine result file => library name in the widget (the reference is SuiteSparse).
const SPARSE_ENGINES = (
    "julia_auto" => "Jabr (Julia)",
    "zig_auto" => "Jabr (Zig)",
    "mumps" => "MUMPS",
    "eigen" => "Eigen",
    "faer" => "faer",
    "smf" => "SMF",
)
const SPARSE_OPS = Dict("chol" => "cholesky", "ldlt" => "ldlt", "lu" => "lu", "qr" => "qr")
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
    return sort(runs; by=r -> (r["machine"], r["run_date"], commit_utc(r["commit_date"])))
end

# ISO 8601 commit date with offset ("2027-01-01T19:09:18+11:00") as UTC, so
# commits made in different time zones order correctly.
function commit_utc(s)
    m = match(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:Z|([+-])(\d\d):(\d\d))$", s)
    m === nothing && error("unrecognized commit_date $(repr(s))")
    t = DateTime(m[1])
    m[2] === nothing && return t
    offset = Minute(60 * parse(Int, m[3]) + parse(Int, m[4]))
    return m[2] == "+" ? t - offset : t + offset
end

short(commit) = first(commit, 7)

function read_tsv(path)
    lines = filter(l -> !isempty(l) && !startswith(l, '#'), readlines(path))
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

# Sparse suite: Float64 factorization time of each engine relative to
# SuiteSparse (CHOLMOD/UMFPACK/SPQR) on the same case and thread count. Only
# verified ("ok") rows count; conv2d Cholesky/LDLT are excluded because the
# matrix is not symmetric (see ../sparse_factorizations/README.md).
function sparse_points(dir)
    ok(r) = startswith(lowercase(get(r, "status", "")), "ok")
    key(r) = (r["label"], r["factor"], parse(Int, get(r, "threads", "1")))
    valid(r) = !(startswith(r["label"], "conv2d") && r["factor"] in ("chol", "ldlt"))
    base = Dict(
        key(r) => parse(Float64, r["ms"]) for
        r in read_tsv(joinpath(dir, "suitesparse.tsv")) if ok(r) && valid(r)
    )
    pts = Point[]
    for (file, lib) in SPARSE_ENGINES
        path = joinpath(dir, "$(file).tsv")
        isfile(path) || continue
        for r in read_tsv(path)
            (ok(r) && valid(r)) || continue
            b = get(base, key(r), NaN)
            t = parse(Float64, r["ms"])
            (isfinite(b) && b > 0 && t > 0) || continue
            push!(
                pts,
                Point(
                    lib,
                    parse(Int, get(r, "threads", "1")),
                    "Float64",
                    SPARSE_OPS[r["factor"]],
                    r["label"],
                    b / t,
                ),
            )
        end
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
    "sparse" => Dict(
        "MUMPS" => "no QR",
        "SMF" => "Cholesky and LDLᵀ only",
        "Eigen" => "QR on 7 of 11 cases",
        "faer" => "QR on 10 of 11 cases",
    ),
)

# Partial coverage specific to the Float64 GEMM README figure.
const FIGURE_SCOPE = Dict("StaticArrays" => "small sizes only")

# ---------------------------------------------------------------------------
# JSON (hand-written: stdlib only)
# ---------------------------------------------------------------------------

jstr(s) = "\"" * replace(string(s), "\\" => "\\\\", "\"" => "\\\"") * "\""
jarr(xs) = "[" * join(xs, ",") * "]"

function suite_json(suite, title, unit, pts; note="")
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
                   "\"note\":" * jstr(note),
                   "\"rows\":" * jarr(rows),
               ],
               ",",
           ) *
           "}"
end

# ---------------------------------------------------------------------------
# SVG (README): panels of ranked bars, each on its own log2 axis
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
    "MUMPS" => "#ef6c00",
    "Eigen" => "#5c6bc0",
    "SMF" => "#8d6e63",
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

# Separate log2 domain and ticks per panel, fitted to that panel's data.
function panel_axis(hs)
    vals = Float64[s for (_, s, _) in hs]
    push!(vals, 1.0)
    logs = log2.(max.(vals, 1e-12))
    lo0, hi0 = extrema(logs)
    span = max(hi0 - lo0, 0.08)
    margin = max(0.12 * span, 0.02)
    lo, hi = lo0 - margin, hi0 + margin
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

# `panels` are (title, suite, headline, caption) tuples; each bar is relative
# to that suite's reference library and `caption` (machine, commit, date) is
# printed under the panel title. `what` names the cases counted ("GEMM"). With
# `shared_axis`, every panel uses one log scale so machines compare directly.
function svg(
    panels,
    theme,
    metas;
    title,
    heading,
    subtitle,
    what,
    figscope=Dict{String,String}(),
    shared_axis=true,
)
    c = THEMES[theme]
    W = 880
    pad = 24
    ncol = min(2, length(panels))
    colw = (W - (ncol + 1) * pad) ÷ ncol
    labelw = 150
    valw = 78
    rowh = 20
    plotw = colw - labelw - valw
    xof(r, x0, lo, hi) = x0 + labelw + plotw * (clamp(log2(r), lo, hi) - lo) / (hi - lo)
    io = IOBuffer()
    prow(i) = maximum(
        length(panels[j][3]) for j in (ncol * (i - 1) + 1):min(ncol * i, length(panels))
    )
    capw = maximum(length(split(panels[j][4], '\n')) for j in eachindex(panels))
    caph = 15 * capw
    ph(i) = 34 + caph + rowh * prow(i) + 26
    top = 66 + 18 * length(metas)
    npanel_rows = cld(length(panels), ncol)
    shown = Set(lib for (_, _, hs, _) in panels for (lib, _, _) in hs)
    notes = ["$(lib): $(v)" for (lib, v) in sort(collect(figscope)) if lib in shown]
    H = top + sum(ph(i) for i in 1:npanel_rows) + (isempty(notes) ? 30 : 60)
    font = "system-ui,-apple-system,'Segoe UI',sans-serif"
    print(
        io,
        """<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" viewBox="0 0 $W $H" font-family="$font" role="img" aria-labelledby="t d">
<title id="t">$(xml(title))</title>
<desc id="d">$(xml(heading)) (1× = same speed as the reference, right = faster), $(shared_axis ? "all panels on one log scale" : "each panel on its own log scale"). $(xml(join(vcat(metas, [replace(p[4], '\n' => " ") for p in panels]), " ")))</desc>
<rect width="$W" height="$H" rx="8" fill="$(c.surface)"/>
<text x="$pad" y="30" font-size="17" font-weight="600" fill="$(c.ink)">$(xml(heading))</text>
<text x="$pad" y="50" font-size="12" fill="$(c.ink2)">$(xml(subtitle))</text>
""",
    )
    for (i, m) in enumerate(metas)
        print(
            io,
            """<text x="$pad" y="$(50 + 18i)" font-size="12" fill="$(c.ink2)">$(xml(m))</text>\n""",
        )
    end
    shared = panel_axis(reduce(vcat, [p[3] for p in panels]))
    y = top
    for row in 1:npanel_rows
        for col in 1:ncol
            idx = ncol * (row - 1) + col
            idx > length(panels) && break
            ptitle, suite, hs, caption = panels[idx]
            base = BASELINE[suite]
            lo, hi, ticks = shared_axis ? shared : panel_axis(hs)
            x0 = pad + (col - 1) * (colw + pad)
            print(
                io,
                """<text x="$x0" y="$(y + 14)" font-size="13" font-weight="600" fill="$(c.ink)">$(xml(ptitle))</text>\n""",
            )
            for (k, line) in enumerate(split(caption, '\n'))
                print(
                    io,
                    """<text x="$x0" y="$(y + 14 + 15k)" font-size="11" fill="$(c.ink2)">$(xml(line))</text>\n""",
                )
            end
            gy0 = y + 26 + caph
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
                scope = get(figscope, lib, "")
                dagger = isempty(scope) ? "" : "†"
                note = isempty(scope) ? "" : " ($(scope))"
                print(
                    io,
                    """<g><title>$(xml(lib)): $(fmtx(s)) $(xml(base)) speed over $n $(xml(what)) cases$(xml(note))</title>""",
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
    if !isempty(notes)
        print(
            io,
            """<text x="$pad" y="$(H - 50)" font-size="11" fill="$(c.ink2)">† Partial coverage (averaged over its own cases): $(xml(join(notes, "; "))).</text>\n""",
        )
    end
    print(
        io,
        """<text x="$pad" y="$(H - 14)" font-size="11" fill="$(c.ink2)">Value · number of $(xml(what)) cases. Per-kernel breakdown: Benchmarking page of the Jabr docs.</text>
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

    # Latest non-quick run per machine. Only its own suites are summarized: a
    # run recorded with --no-blas or --no-fact hides the other suite of older
    # runs, whose commit and date would differ from the ones shown.
    latest = Dict{String,Any}[]
    for m in machines
        full = [r for r in runs if r["machine"] == m && !get(r, "quick", false)]
        isempty(full) && continue
        push!(latest, last(full))
    end
    isempty(latest) && error("no full (non --quick) runs to summarize")
    sort!(latest; by=r -> (r["run_date"], commit_utc(r["commit_date"])), rev=true)
    # Sparse results: one directory per machine under
    # ../sparse_factorizations/results/<machine>/, each with a run.toml naming
    # the machine (which must also have a recorded BLAS/factorization run).
    sparse = Dict{String,Any}()
    if isdir(SPARSE_RESULTS)
        for d in sort(readdir(SPARSE_RESULTS; join=true))
            toml = joinpath(d, "run.toml")
            isfile(toml) || continue
            meta = TOML.parsefile(toml)
            m = meta["machine"]
            basename(d) == m ||
                error("$(toml): machine $(m) does not match its directory $(basename(d))")
            any(r -> r["machine"] == m, latest) ||
                error("$(toml): machine $(m) has no recorded run")
            sparse[m] = (meta, sparse_points(d))
        end
    end
    nsparse = sum(length(last(v)) for v in values(sparse); init=0)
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
        if haskey(sparse, r["machine"]) && !isempty(last(sparse[r["machine"]]))
            smeta, spts = sparse[r["machine"]]
            push!(
                suites,
                "\"sparse\":" * suite_json(
                    "sparse",
                    "Sparse factorizations",
                    "ms",
                    spts;
                    note=get(smeta, "notes", ""),
                ),
            )
        end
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

    # README figures: one per operation, with the latest runs of the two most
    # recently recorded machines side by side on a shared log scale.
    shown = latest[1:min(2, length(latest))]
    caption(r) = "commit $(short(r["commit"])) of $(first(r["commit_date"], 10))$(get(r, "dirty", false) ? " (+ local changes)" : ""), run $(r["run_date"])"
    f64(pts) = [p for p in pts if p.type == "Float64"]
    function machine_panels(select, suite, threads)
        out = Any[]
        for r in shown
            pts = select(r)
            hs = headline(pts, threads)
            isempty(hs) || push!(out, (r["label"], suite, hs, caption(r)))
        end
        return out
    end
    gemm_panels = machine_panels(
        r -> [p for p in f64(points[r["machine"]][1]) if p.op in ("gemm_nn", "gemm_nt")],
        "blas",
        4,
    )
    chol_panels = machine_panels(
        r -> [p for p in f64(points[r["machine"]][2]) if p.op == "cholesky"], "fact", 4
    )
    # Sparse Cholesky: the two most recently recorded machines with sparse
    # results.
    sparse_panels = Any[]
    for r in latest
        length(sparse_panels) == 2 && break
        haskey(sparse, r["machine"]) || continue
        smeta, spts = sparse[r["machine"]]
        hs = headline([p for p in spts if p.op == "cholesky"], 1)
        isempty(hs) && continue
        push!(
            sparse_panels,
            (
                r["label"],
                "sparse",
                hs,
                "1 thread; Jabr commit $(short(smeta["commit"])); external engines on the same host",
            ),
        )
    end
    figures = (
        (
            "summary",
            gemm_panels,
            "Jabr Float64 GEMM benchmark summary: speed relative to OpenBLAS",
            "Float64 GEMM speed relative to OpenBLAS (geometric mean over sizes)",
            "GEMM NN/NT, Float64, 4 threads, latest run per machine. Right of 1× = faster.",
            "GEMM",
            FIGURE_SCOPE,
        ),
        (
            "cholesky",
            chol_panels,
            "Jabr Float64 dense Cholesky benchmark summary: speed relative to LAPACK",
            "Float64 dense Cholesky speed relative to LAPACK (geometric mean over sizes)",
            "Dense Cholesky, Float64, 4 threads, latest run per machine. Right of 1× = faster.",
            "Cholesky",
            Dict{String,String}(),
        ),
        (
            "sparse-cholesky",
            sparse_panels,
            "Jabr Float64 sparse Cholesky benchmark summary: speed relative to SuiteSparse CHOLMOD",
            "Float64 sparse Cholesky speed relative to SuiteSparse CHOLMOD (geometric mean over matrices)",
            "Sparse Cholesky, Float64, 1 thread. Right of 1× = faster.",
            "sparse Cholesky",
            Dict{String,String}(),
        ),
    )
    for (name, panels, title, heading, subtitle, what, figscope) in figures
        isempty(panels) && continue
        for theme in ("light", "dark")
            write(
                joinpath(RESULTS, "$(name)-$(theme).svg"),
                svg(
                    panels,
                    theme,
                    String[];
                    title=title,
                    heading=heading,
                    subtitle=subtitle,
                    what=what,
                    figscope=figscope,
                ),
            )
        end
    end
    println("README figures: ", join([r["dir"] for r in shown], ", "))
    for (name, panels) in (
            ("GEMM", gemm_panels),
            ("Dense Cholesky", chol_panels),
            ("Sparse Cholesky", sparse_panels),
        ),
        (title, _, hs, _) in panels

        println(name, " — ", title)
        for (lib, s, n) in hs
            @printf("  %-24s %6.2f×  (%d cases)\n", lib, s, n)
        end
    end
    println(
        "$(length(runs)) run(s) on $(length(machines)) machine(s), $(nsparse) sparse case(s); wrote index.json, summary.json, summary-*.svg, cholesky-*.svg, sparse-cholesky-*.svg in ",
        RESULTS,
    )
    return nothing
end

main()
