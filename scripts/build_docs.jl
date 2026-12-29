#!/usr/bin/env julia
# Dependency-free static HTML renderer for the Jabr Markdown docs.
# Uses only Julia stdlib `Markdown`; code blocks are highlighted at build time by
# scripts/highlight.jl (no client-side JavaScript).
#
# Usage:
#   julia --startup-file=no scripts/build_docs.jl
# Output:
#   docs/site/index.html, api.html, architecture.html, blas3.html,
#   benchmarking.html, comparison.html

using Markdown

include(joinpath(@__DIR__, "highlight.jl"))

const ROOT = normpath(joinpath(@__DIR__, ".."))
const OUT = joinpath(ROOT, "docs", "site")

const PAGES = [
    ("index", "Overview", joinpath(ROOT, "docs", "index.md")),
    ("julia", "Julia matrix API", joinpath(ROOT, "docs", "julia.md")),
    ("blas", "Jabr.BLAS", joinpath(ROOT, "docs", "blas.md")),
    ("zig", "Zig matrix API", joinpath(ROOT, "docs", "zig.md")),
    ("capi", "C ABI", joinpath(ROOT, "docs", "capi.md")),
    ("api", "BLAS-3 sugar", joinpath(ROOT, "docs", "api.md")),
    ("architecture", "Architecture", joinpath(ROOT, "docs", "architecture.md")),
    ("blas12", "BLAS-1/2 kernels", joinpath(ROOT, "docs", "blas12.md")),
    ("blas3", "BLAS-3 kernels", joinpath(ROOT, "docs", "blas3.md")),
    ("benchmarking", "Benchmarking", joinpath(ROOT, "docs", "benchmarking.md")),
    ("comparison", "Library comparison", joinpath(ROOT, "docs", "comparison.md")),
]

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

function rewrite_links(html::String)
    # Convert relative Markdown links to rendered flat .html pages.
    return replace(html, r"href=\"([^\"]*?/)?([^/\"#]+)\.md(#[^\"]*)?\"" => s"href=\"\2.html\3\"")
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

function render_page(slug, title, source, current)
    md = Markdown.parse(read(source, String))
    body = sprint(io -> show(io, MIME("text/html"), md))
    body = add_heading_ids(highlight_code_blocks(rewrite_links(body)))
    ptitle = page_title(body, title)
    nav = join([begin
        cls = name == current ? " class=\"active\"" : ""
        "<a href=\"$(name).html\"$(cls)>$(label)</a>"
    end for (name, label, _) in PAGES], "\n")
    extra = slug == "benchmarking" ? BENCH_JS : ""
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
$(extra)
</main>
</div>
</body>
</html>
"""
end

function main()
    mkpath(OUT)
    for (slug, label, source) in PAGES
        isfile(source) || error("missing docs source: $source")
        html = render_page(slug, label, source, slug)
        write(joinpath(OUT, "$(slug).html"), html)
    end
    println("Rendered $(length(PAGES)) pages to $OUT")
    println("Open: file://$(joinpath(OUT, "index.html"))")
    return nothing
end

main()
