#!/usr/bin/env julia
# Dependency-free static HTML renderer for the Jabr Markdown docs.
# Uses only Julia stdlib `Markdown`; code blocks are highlighted at build time by
# scripts/highlight.jl (no client-side JavaScript).
#
# Usage:
#   julia --startup-file=no scripts/build_docs.jl
# Output:
#   docs/site/index.html, julia/*.html, zig/*.html, capi.html,
#   architecture.html, kernel-design.html, benchmarking.html

using Markdown

include(joinpath(@__DIR__, "highlight.jl"))

const ROOT = normpath(joinpath(@__DIR__, ".."))
const OUT = joinpath(ROOT, "docs", "site")

const PAGES = [
    (slug="index", label="Overview", source="docs/index.md", lang=:shared, section=:home),
    (slug="julia/index", label="Quick start", source="docs/julia/index.md", lang=:julia, section=:start),
    (slug="julia/matrices", label="Matrices and views", source="docs/julia/matrices.md", lang=:julia, section=:core),
    (slug="julia/operations", label="Operations", source="docs/julia/operations.md", lang=:julia, section=:core),
    (slug="julia/factorizations", label="Dense factorizations", source="docs/julia/factorizations.md", lang=:julia, section=:core),
    (slug="julia/sugar", label="Explicit BLAS calls", source="docs/julia/sugar.md", lang=:julia, section=:reference),
    (slug="julia/blas", label="Jabr.BLAS", source="docs/julia/blas.md", lang=:julia, section=:reference),
    (slug="julia/low-level", label="Low-level kernels", source="docs/julia/low-level.md", lang=:julia, section=:reference),
    (slug="julia/examples", label="Full example", source="docs/julia/examples.md", lang=:julia, section=:example),
    (slug="zig/index", label="Quick start", source="docs/zig/index.md", lang=:zig, section=:start),
    (slug="zig/matrices", label="Matrices, vectors and views", source="docs/zig/matrices.md", lang=:zig, section=:core),
    (slug="zig/operations", label="Operations", source="docs/zig/operations.md", lang=:zig, section=:core),
    (slug="zig/factorizations", label="Dense factorizations", source="docs/zig/factorizations.md", lang=:zig, section=:core),
    (slug="zig/sugar", label="Explicit BLAS calls", source="docs/zig/sugar.md", lang=:zig, section=:reference),
    (slug="zig/low-level", label="Low-level kernels", source="docs/zig/low-level.md", lang=:zig, section=:reference),
    (slug="zig/examples", label="Full example", source="docs/zig/examples.md", lang=:zig, section=:example),
    (slug="capi", label="C ABI", source="docs/capi.md", lang=:shared, section=:reference),
    (slug="architecture", label="Architecture", source="docs/architecture.md", lang=:shared, section=:reference),
    (slug="kernel-design", label="Kernel design", source="docs/kernel-design.md", lang=:shared, section=:reference),
    (slug="benchmarking", label="Benchmarking", source="docs/benchmarking.md", lang=:shared, section=:reference),
]

const SOURCE_TO_SLUG = Dict(
    normpath(joinpath(ROOT, page.source)) => page.slug for page in PAGES
)

const SECTION_LABELS = Dict(
    :start => "Start here",
    :core => "Core API",
    :reference => "Reference",
    :example => "Example",
)

# When switching language, land on the closest equivalent guide page.
const COUNTERPARTS = Dict(
    "julia/index" => "zig/index",
    "julia/matrices" => "zig/matrices",
    "julia/operations" => "zig/operations",
    "julia/factorizations" => "zig/factorizations",
    "julia/sugar" => "zig/sugar",
    "julia/blas" => "zig/operations",
    "julia/low-level" => "zig/low-level",
    "julia/examples" => "zig/examples",
    "zig/index" => "julia/index",
    "zig/matrices" => "julia/matrices",
    "zig/operations" => "julia/operations",
    "zig/factorizations" => "julia/factorizations",
    "zig/sugar" => "julia/sugar",
    "zig/low-level" => "julia/low-level",
    "zig/examples" => "julia/examples",
)

function switch_target(page, lang::Symbol)
    if page.lang === :shared
        return lang === :julia ? "julia/index" : "zig/index"
    end
    fallback = lang === :julia ? "julia/index" : "zig/index"
    return get(COUNTERPARTS, page.slug, fallback)
end

const CSS = """
:root { color-scheme: light dark; --bg:#ffffff; --fg:#1f2328; --muted:#59636e;
  --accent:#0969da; --border:#d0d7de; --code:#f6f8fa; --side:#f6f8fa;
  --hl-comment:#59636e; --hl-string:#0a3069; --hl-keyword:#cf222e;
  --hl-type:#953800; --hl-fn:#8250df; --hl-number:#0550ae;
  --hl-macro:#116329; --hl-variable:#0550ae; }
@media (prefers-color-scheme: dark) { :root { --bg:#0d1117; --fg:#e6edf3;
  --muted:#8b949e; --accent:#58a6ff; --border:#30363d; --code:#161b22;
  --side:#010409;
  --hl-comment:#8b949e; --hl-string:#a5d6ff; --hl-keyword:#ff7b72;
  --hl-type:#ffa657; --hl-fn:#d2a8ff; --hl-number:#79c0ff;
  --hl-macro:#7ee787; --hl-variable:#79c0ff; } }
* { box-sizing: border-box; }
body { margin:0; font: 16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",
  Helvetica,Arial,sans-serif; background:var(--bg); color:var(--fg); }
.layout { display:grid; grid-template-columns: 250px minmax(0, 1fr); min-height:100vh; }
nav.sidebar { background:var(--side); border-right:1px solid var(--border);
  padding:1.25rem 1rem; position:sticky; top:0; align-self:start; height:100vh; overflow:auto; }
nav.sidebar h1 { font-size:1.15rem; margin:0 0 .25rem; }
nav.sidebar p { color:var(--muted); font-size:.82rem; margin:0 0 1rem; }
nav.sidebar a { display:block; padding:.32rem .55rem; margin:.12rem 0;
  border-radius:6px; color:var(--fg); text-decoration:none; font-size:.94rem; }
nav.sidebar a:hover { background:var(--border); }
nav.sidebar a.active { background:var(--accent); color:#fff; font-weight:600; }
nav.sidebar a.source { margin-top:1rem; border-top:1px solid var(--border);
  border-radius:0; padding-top:.75rem; color:var(--muted); }
.lang-switch { display:flex; gap:.25rem; padding:.2rem; margin:0 0 .65rem;
  background:var(--bg); border:1px solid var(--border); border-radius:8px; }
nav.sidebar .lang-switch a { flex:1; text-align:center; margin:0; padding:.3rem .4rem;
  font-size:.86rem; font-weight:600; border-radius:6px; color:var(--muted); }
nav.sidebar .lang-switch a:hover { background:var(--border); color:var(--fg); }
nav.sidebar .lang-switch a.active { background:var(--accent); color:#fff; }
.nav-group { margin-top:.75rem; padding-top:.65rem; border-top:1px solid var(--border); }
.nav-label { font-size:.72rem; font-weight:700; letter-spacing:.04em;
  text-transform:uppercase; color:var(--muted); padding:0 .55rem .2rem; }
.nav-sub { font-size:.75rem; font-weight:600; color:var(--muted); padding:.45rem .55rem .1rem; }
.pager { display:flex; justify-content:space-between; gap:1rem; margin-top:2.5rem;
  padding-top:1rem; border-top:1px solid var(--border); font-weight:600; }
.pager a { text-decoration:none; }
.pager .next { margin-left:auto; text-align:right; }
main { padding:2rem 2.5rem 4rem; max-width:1050px; }
h1,h2,h3 { line-height:1.25; margin-top:1.6em; }
h1 { margin-top:0; border-bottom:1px solid var(--border); padding-bottom:.35rem; }
h2 { border-bottom:1px solid var(--border); padding-bottom:.25rem; }
a { color:var(--accent); }
code { background:var(--code); padding:.12em .35em; border-radius:4px;
  font: .9em ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace; }
pre { background:var(--code); border:1px solid var(--border); border-radius:8px;
  padding:1rem; overflow:auto; }
pre code { background:transparent; padding:0; }
table { border-collapse:collapse; width:100%; margin:1rem 0; font-size:.9rem; }
th,td { border:1px solid var(--border); padding:.35rem .55rem; text-align:left; }
th { background:var(--code); }
blockquote { margin:1rem 0; padding:.4rem 1rem; border-left:4px solid var(--border); color:var(--muted); }

.thread-controls { display:flex; gap:1rem; align-items:center; margin:1rem 0 1.25rem; flex-wrap:wrap; }
.thread-controls label { display:flex; gap:.45rem; align-items:center; font-weight:600; font-size:.92rem; }
.thread-controls select { font: inherit; padding:.35rem .55rem; border-radius:6px; border:1px solid var(--border);
  background:var(--bg); color:var(--fg); }
@media (max-width: 760px) {
  .layout { grid-template-columns: 1fr; }
  nav.sidebar { position:static; height:auto; border-right:0; border-bottom:1px solid var(--border); }
  main { padding:1.25rem; }
}
"""

const BENCH_JS = raw"""
<script>
(function() {
  const headings = Array.from(document.querySelectorAll('main h3'));
  const entries = [];
  const headingRe = /^(\d+)\s+thread\s+(Float64|Float32|ComplexF64|ComplexF32)$/i;
  let placeholder = null;
  for (const h of headings) {
    const m = h.textContent.trim().match(headingRe);
    if (!m) continue;
    const table = h.nextElementSibling;
    if (!table || table.tagName !== 'TABLE') continue;
    if (!placeholder) {
      placeholder = document.createComment('benchmark-table');
      h.parentNode.insertBefore(placeholder, h);
    }
    const allRows = Array.from(table.querySelectorAll('tr'));
    const headers = Array.from(allRows[0].querySelectorAll('th,td')).map(c => c.textContent.trim());
    const rows = allRows.slice(1).map(tr => {
      const cells = Array.from(tr.querySelectorAll('td,th')).map(td => td.textContent.trim());
      const obj = { threads: m[1], type: m[2] };
      headers.forEach((name, i) => { obj[name] = cells[i]; });
      return obj;
    });
    entries.push(...rows);
    table.remove();
    h.remove();
  }
  if (!entries.length) return;
  const unique = (xs) => Array.from(new Set(xs));
  const kernels = unique(entries.map(e => e.Kernel));
  const types = unique(entries.map(e => e.type));
  const threadVals = unique(entries.map(e => e.threads)).sort((a, b) => Number(a) - Number(b));
  const controls = document.createElement('div');
  controls.className = 'thread-controls';
  const opts = (vals, selected) => vals.map(v =>
    '<option value="' + v + '"' + (v === selected ? ' selected' : '') + '>' + v + '</option>'
  ).join('');
  controls.innerHTML =
    '<label>Kernel <select id="kernel-select">' +
      opts(['All'].concat(kernels), 'All') +
    '</select></label>' +
    '<label>Threads <select id="thread-select">' +
      opts(threadVals.concat(['All']), threadVals.includes('1') ? '1' : threadVals[0]) +
    '</select></label>' +
    '<label>Number type <select id="type-select">' +
      opts(types.concat(['All']), types.includes('Float64') ? 'Float64' : types[0]) +
    '</select></label>' +
    '<label>Language <select id="language-select">' +
      '<option value="All" selected>All</option>' +
      '<option value="Julia">Julia</option>' +
      '<option value="Zig">Zig</option>' +
      '<option value="OpenBLAS">OpenBLAS</option>' +
    '</select></label>';
  const table = document.createElement('table');
  const thead = document.createElement('thead');
  const tbody = document.createElement('tbody');
  table.appendChild(thead);
  table.appendChild(tbody);
  placeholder.parentNode.insertBefore(controls, placeholder);
  placeholder.parentNode.insertBefore(table, placeholder);
  placeholder.remove();
  const allMetricCols = ['Julia ms', 'Zig ms', 'OpenBLAS ms',
                         'Julia GF/s', 'Zig GF/s', 'OpenBLAS GF/s',
                         'Julia/OpenBLAS', 'Zig/OpenBLAS'];
  function metricColsFor(lang) {
    if (lang === 'All') return allMetricCols;
    if (lang === 'Julia') return ['Julia ms', 'Julia GF/s', 'Julia/OpenBLAS'];
    if (lang === 'Zig') return ['Zig ms', 'Zig GF/s', 'Zig/OpenBLAS'];
    return ['OpenBLAS ms', 'OpenBLAS GF/s'];
  }
  function render() {
    const kernel = controls.querySelector('#kernel-select').value;
    const th = controls.querySelector('#thread-select').value;
    const ty = controls.querySelector('#type-select').value;
    const lang = controls.querySelector('#language-select').value;
    const showThreads = th === 'All';
    const showType = ty === 'All';
    const cols = ['Kernel'];
    if (showType) cols.push('Type');
    if (showThreads) cols.push('Threads');
    cols.push('Size');
    const metricCols = metricColsFor(lang);
    cols.push(...metricCols);
    thead.innerHTML = '<tr>' + cols.map(c => '<th>' + c + '</th>').join('') + '</tr>';
    const filtered = entries.filter(e =>
      (kernel === 'All' || e.Kernel === kernel) &&
      (th === 'All' || e.threads === th) &&
      (ty === 'All' || e.type === ty));
    tbody.innerHTML = filtered.map(e => {
      const cells = cols.map(c => {
        const value = c === 'Type' ? e.type : c === 'Threads' ? e.threads : e[c];
        return '<td>' + value + '</td>';
      }).join('');
      return '<tr>' + cells + '</tr>';
    }).join('');
  }
  controls.addEventListener('change', render);
  render();
})();
</script>
"""

function rel_href(from_slug::String, to_slug::String)
    from_dir = isempty(dirname(from_slug)) ? "/" : "/" * dirname(from_slug)
    target = "/" * to_slug
    return relpath(target, from_dir) * ".html"
end

function rewrite_links(html::String, page)
    # Resolve relative Markdown links against the source Markdown tree, then
    # rewrite them to the corresponding output HTML path (preserving `#fragment`).
    return replace(html, r"href=\"([^\"]+)\"" => function (m)
        mm = match(r"href=\"([^\"]+)\"", m)
        mm === nothing && return m
        href = mm.captures[1]
        (startswith(href, "http://") || startswith(href, "https://") ||
         startswith(href, "mailto:") || startswith(href, "#") ||
         startswith(href, "/")) && return m
        parts = split(href, "#"; limit=2)
        path = String(parts[1])
        frag = length(parts) == 2 ? String(parts[2]) : ""
        endswith(path, ".md") || return m
        source_file = normpath(joinpath(ROOT, page.source))
        target = normpath(joinpath(dirname(source_file), path))
        slug = get(SOURCE_TO_SLUG, target, nothing)
        slug === nothing && return m
        new_href = rel_href(page.slug, slug) * (isempty(frag) ? "" : "#" * frag)
        return "href=\"" * new_href * "\""
    end)
end

# GitHub-style heading ids, so `page.md#some-heading` links work on the site
# as they do on GitHub: lowercase text, punctuation dropped, spaces to
# hyphens, and `-1`, `-2`, ... suffixes for repeated headings.
function add_heading_ids(html::String)
    seen = Dict{String,Int}()
    return replace(html, r"<h([1-6])>(.*?)</h\1>"s => function (m)
        mm = match(r"<h([1-6])>(.*?)</h\1>"s, m)
        level, inner = mm.captures
        text = replace(inner, r"<[^>]+>" => "")
        text = replace(text, "&amp;" => "&", "&lt;" => "<", "&gt;" => ">", "&#39;" => "'", "&quot;" => "\"")
        slug = lowercase(text)
        slug = replace(slug, r"[^\p{L}\p{N}\s_-]" => "")
        slug = replace(strip(slug), r"\s" => "-")
        n = get(seen, slug, 0)
        seen[slug] = n + 1
        id = n == 0 ? slug : "$(slug)-$(n)"
        return "<h$(level) id=\"$(id)\">$(inner)</h$(level)>"
    end)
end

function page_title(html::String, fallback::String)
    m = match(r"<h1>(.*?)</h1>"s, html)
    m === nothing && return fallback
    t = replace(m.captures[1], r"<[^>]+>" => "")
    t = replace(t, "&amp;" => "&", "&lt;" => "<", "&gt;" => ">", "&#39;" => "'", "&quot;" => "\"")
    return strip(t)
end

const SOURCE_URL = "https://github.com/mohdibntarek/Jabr"

function nav_link(current, target_slug::String, label::String)
    cls = current.slug == target_slug ? " class=\"active\"" : ""
    return "<a href=\"$(rel_href(current.slug, target_slug))\"$(cls)>$(label)</a>"
end

function render_nav(page)
    parts = String[]
    jcls = page.lang === :julia ? " class=\"active\"" : ""
    zcls = page.lang === :zig ? " class=\"active\"" : ""
    jtarget = page.lang === :julia ? "julia/index" : switch_target(page, :julia)
    ztarget = page.lang === :zig ? "zig/index" : switch_target(page, :zig)
    push!(parts, "<div class=\"lang-switch\" role=\"group\" aria-label=\"Language\">")
    push!(parts, "  <a href=\"$(rel_href(page.slug, jtarget))\"$(jcls)>Julia</a>")
    push!(parts, "  <a href=\"$(rel_href(page.slug, ztarget))\"$(zcls)>Zig</a>")
    push!(parts, "</div>")
    push!(parts, nav_link(page, "index", "Overview"))
    if page.lang === :shared
        push!(parts, "<div class=\"nav-group\"><div class=\"nav-label\">Language guides</div>")
        push!(parts, nav_link(page, "julia/index", "Julia guide →"))
        push!(parts, nav_link(page, "zig/index", "Zig guide →"))
        push!(parts, "</div>")
    else
        guide_name = page.lang === :julia ? "Julia guide" : "Zig guide"
        push!(parts, "<div class=\"nav-group\"><div class=\"nav-label\">$(guide_name)</div>")
        current_section = nothing
        for p in PAGES
            p.lang === page.lang || continue
            if p.section != current_section
                current_section = p.section
                if p.section !== :start
                    push!(parts, "<div class=\"nav-sub\">$(SECTION_LABELS[p.section])</div>")
                end
            end
            push!(parts, nav_link(page, p.slug, p.label))
        end
        push!(parts, "</div>")
    end
    push!(parts, "<div class=\"nav-group\"><div class=\"nav-label\">Project reference</div>")
    for p in PAGES
        (p.lang === :shared && p.slug != "index") || continue
        push!(parts, nav_link(page, p.slug, p.label))
    end
    push!(parts, "</div>")
    return join(parts, "\n")
end

function render_pager(page)
    page.lang === :shared && return ""
    guide = [p for p in PAGES if p.lang === page.lang]
    idx = findfirst(p -> p.slug == page.slug, guide)
    idx === nothing && return ""
    prev = idx > 1 ? guide[idx - 1] : nothing
    nxt = idx < length(guide) ? guide[idx + 1] : nothing
    (prev === nothing && nxt === nothing) && return ""
    parts = String["<nav class=\"pager\" aria-label=\"Guide pages\">"]
    if prev === nothing
        push!(parts, "<span></span>")
    else
        push!(parts, "<a class=\"prev\" href=\"$(rel_href(page.slug, prev.slug))\">← $(prev.label)</a>")
    end
    if nxt === nothing
        push!(parts, "<span></span>")
    else
        push!(parts, "<a class=\"next\" href=\"$(rel_href(page.slug, nxt.slug))\">$(nxt.label) →</a>")
    end
    push!(parts, "</nav>")
    return join(parts, "\n")
end

function render_page(page)
    source = joinpath(ROOT, page.source)
    md = Markdown.parse(read(source, String))
    body = sprint(io -> show(io, MIME("text/html"), md))
    body = add_heading_ids(highlight_code_blocks(rewrite_links(body, page)))
    ptitle = page_title(body, page.label)
    nav = render_nav(page)
    pager = render_pager(page)
    extra = page.slug == "benchmarking" ? BENCH_JS : ""
    return """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$(ptitle) — Jabr docs</title>
<style>$(CSS)$(HIGHLIGHT_CSS)</style>
</head>
<body>
<div class="layout">
<nav class="sidebar">
<h1>Jabr</h1>
<p>Matrix algebra in Julia and Zig</p>
$(nav)
<a class="source" href="$(SOURCE_URL)">Source on GitHub ↗</a>
</nav>
<main>
$(body)
$(pager)
$(extra)
</main>
</div>
</body>
</html>
"""
end

function main()
    rm(OUT; recursive=true, force=true)
    mkpath(OUT)
    for page in PAGES
        source = joinpath(ROOT, page.source)
        isfile(source) || error("missing docs source: $source")
        html = render_page(page)
        outpath = joinpath(OUT, page.slug * ".html")
        mkpath(dirname(outpath))
        write(outpath, html)
    end
    println("Rendered $(length(PAGES)) pages to $OUT")
    println("Open: file://$(joinpath(OUT, "index.html"))")
    return nothing
end

main()
