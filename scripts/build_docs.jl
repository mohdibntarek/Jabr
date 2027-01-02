#!/usr/bin/env julia
# Dependency-free static HTML renderer for the Jabr Markdown docs.
# Uses only Julia stdlib `Markdown`; code blocks are highlighted at build time by
# scripts/highlight.jl. The only client-side JavaScript is small inline
# progressive enhancement: the masthead rain, folding the contents on phones,
# and the benchmark table filters.
#
# Usage:
#   julia --startup-file=no scripts/build_docs.jl
# Output:
#   One HTML tree per language: julia/, zig/, python/, typescript/, webassembly/,
#   r/, go/, rust/, cpp/ and more. The shared pages (overview, C ABI, ...) are
#   rendered once into each language's tree, so they keep that language's
#   navigation. docs/site/index.html and the old top-level shared URLs
#   (capi.html, benchmarking.html, ...) redirect into the Julia tree.

using Markdown

include(joinpath(@__DIR__, "highlight.jl"))

const ROOT = normpath(joinpath(@__DIR__, ".."))
const OUT = joinpath(ROOT, "docs", "site")

const LANGS = (
    :julia,
    :zig,
    :python,
    :typescript,
    :javascript,
    :webassembly,
    :r,
    :go,
    :rust,
    :cpp,
    :csharp,
    :java,
    :kotlin,
    :swift,
    :fortran,
    :fsharp,
    :mojo,
)
const LANG_NAMES = Dict(
    :julia => "Julia",
    :zig => "Zig",
    :python => "Python",
    :typescript => "TypeScript",
    :javascript => "JavaScript",
    :webassembly => "WebAssembly",
    :r => "R",
    :go => "Go",
    :rust => "Rust",
    :cpp => "C++",
    :csharp => "C#",
    :java => "Java",
    :kotlin => "Kotlin",
    :swift => "Swift",
    :fortran => "Fortran",
    :fsharp => "F#",
    :mojo => "Mojo",
)

# Extra selector entries that share an existing language guide.
const LANG_ALIASES = Dict(:typescript => [(key=:javascript, label="JavaScript", anchor="")])

const LANG_LOGO_DIR = joinpath(ROOT, "docs", "assets", "logos")
const LANG_LOGO_CACHE = Dict{Symbol,String}()

function lang_logo(lang::Symbol)
    return get!(LANG_LOGO_CACHE, lang) do
        path = joinpath(LANG_LOGO_DIR, "$(lang).svg")
        isfile(path) || error("missing language logo: $path")
        svg = read(path, String)
        svg = replace(svg, r"<title>.*?</title>"s => "")
        svg = replace(
            svg,
            "<svg " => "<svg class=\"lang-logo\" aria-hidden=\"true\" focusable=\"false\" ",
        )
        return strip(svg)
    end
end

# Language-independent pages. `old` is the pre-split top-level URL, kept as a
# redirect so existing links (README, bookmarks) still work.
const SHARED_PAGES = [
    (name="overview", label="Overview", source="docs/index.md", section=:home, old="index"),
    (name="capi", label="C ABI", source="docs/capi.md", section=:project, old="capi"),
    (
        name="architecture",
        label="Architecture",
        source="docs/architecture.md",
        section=:project,
        old="architecture",
    ),
    (
        name="kernel-design",
        label="Kernel design",
        source="docs/kernel-design.md",
        section=:project,
        old="kernel-design",
    ),
    (
        name="benchmarking",
        label="Benchmarking",
        source="docs/benchmarking.md",
        section=:project,
        old="benchmarking",
    ),
]

const GUIDE_PAGES = [
    (
        slug="julia/index",
        label="Quick start",
        source="docs/julia/index.md",
        lang=:julia,
        section=:start,
    ),
    (
        slug="julia/matrices",
        label="Matrices and views",
        source="docs/julia/matrices.md",
        lang=:julia,
        section=:core,
    ),
    (
        slug="julia/operations",
        label="Operations",
        source="docs/julia/operations.md",
        lang=:julia,
        section=:core,
    ),
    (
        slug="julia/factorizations",
        label="Dense and sparse factorizations",
        source="docs/julia/factorizations.md",
        lang=:julia,
        section=:core,
    ),
    (
        slug="julia/sugar",
        label="Explicit BLAS calls",
        source="docs/julia/sugar.md",
        lang=:julia,
        section=:reference,
    ),
    (
        slug="julia/blas",
        label="Jabr.BLAS",
        source="docs/julia/blas.md",
        lang=:julia,
        section=:reference,
    ),
    (
        slug="julia/low-level",
        label="Low-level kernels",
        source="docs/julia/low-level.md",
        lang=:julia,
        section=:reference,
    ),
    (
        slug="julia/examples",
        label="Full example",
        source="docs/julia/examples.md",
        lang=:julia,
        section=:example,
    ),
    (
        slug="zig/index",
        label="Quick start",
        source="docs/zig/index.md",
        lang=:zig,
        section=:start,
    ),
    (
        slug="zig/matrices",
        label="Matrices, vectors and views",
        source="docs/zig/matrices.md",
        lang=:zig,
        section=:core,
    ),
    (
        slug="zig/operations",
        label="Operations",
        source="docs/zig/operations.md",
        lang=:zig,
        section=:core,
    ),
    (
        slug="zig/factorizations",
        label="Dense and sparse factorizations",
        source="docs/zig/factorizations.md",
        lang=:zig,
        section=:core,
    ),
    (
        slug="zig/sugar",
        label="Explicit BLAS calls",
        source="docs/zig/sugar.md",
        lang=:zig,
        section=:reference,
    ),
    (
        slug="zig/low-level",
        label="Low-level kernels",
        source="docs/zig/low-level.md",
        lang=:zig,
        section=:reference,
    ),
    (
        slug="zig/examples",
        label="Full example",
        source="docs/zig/examples.md",
        lang=:zig,
        section=:example,
    ),
    (
        slug="python/index",
        label="Quick start",
        source="docs/python/index.md",
        lang=:python,
        section=:start,
    ),
    (
        slug="python/arrays",
        label="Arrays and interop",
        source="docs/python/arrays.md",
        lang=:python,
        section=:core,
    ),
    (
        slug="python/operations",
        label="Operations and BLAS",
        source="docs/python/operations.md",
        lang=:python,
        section=:core,
    ),
    (
        slug="python/factorizations",
        label="Dense and sparse factorizations",
        source="docs/python/factorizations.md",
        lang=:python,
        section=:core,
    ),
    (
        slug="python/linearalgebra",
        label="Julia LinearAlgebra API",
        source="docs/python/linearalgebra.md",
        lang=:python,
        section=:reference,
    ),
    (
        slug="python/examples",
        label="Full example",
        source="docs/python/examples.md",
        lang=:python,
        section=:example,
    ),
    (
        slug="typescript/index",
        label="Quick start",
        source="docs/typescript/index.md",
        lang=:typescript,
        section=:start,
    ),
    (
        slug="typescript/matrices",
        label="Matrices and views",
        source="docs/typescript/matrices.md",
        lang=:typescript,
        section=:core,
    ),
    (
        slug="typescript/operations",
        label="Operations",
        source="docs/typescript/operations.md",
        lang=:typescript,
        section=:core,
    ),
    (
        slug="typescript/numpy",
        label="NumPy API",
        source="docs/typescript/numpy.md",
        lang=:typescript,
        section=:core,
    ),
    (
        slug="typescript/factorizations",
        label="Dense and sparse factorizations",
        source="docs/typescript/factorizations.md",
        lang=:typescript,
        section=:core,
    ),
    (
        slug="typescript/blas",
        label="Jabr.BLAS",
        source="docs/typescript/blas.md",
        lang=:typescript,
        section=:reference,
    ),
    (
        slug="typescript/examples",
        label="Full example",
        source="docs/typescript/examples.md",
        lang=:typescript,
        section=:example,
    ),
    (
        slug="javascript/index",
        label="Quick start",
        source="docs/javascript/index.md",
        lang=:javascript,
        section=:start,
    ),
    (
        slug="javascript/matrices",
        label="Matrices and vectors",
        source="docs/javascript/matrices.md",
        lang=:javascript,
        section=:core,
    ),
    (
        slug="javascript/operations",
        label="Operations and BLAS",
        source="docs/javascript/operations.md",
        lang=:javascript,
        section=:core,
    ),
    (
        slug="javascript/factorizations",
        label="Dense and sparse factorizations",
        source="docs/javascript/factorizations.md",
        lang=:javascript,
        section=:core,
    ),
    (
        slug="javascript/blas",
        label="Jabr.BLAS",
        source="docs/javascript/blas.md",
        lang=:javascript,
        section=:reference,
    ),
    (
        slug="javascript/numpy",
        label="NumPy-style API",
        source="docs/javascript/numpy.md",
        lang=:javascript,
        section=:reference,
    ),
    (
        slug="javascript/examples",
        label="Full example",
        source="docs/javascript/examples.md",
        lang=:javascript,
        section=:example,
    ),
    (
        slug="webassembly/index",
        label="Quick start",
        source="docs/webassembly/index.md",
        lang=:webassembly,
        section=:start,
    ),
    (
        slug="webassembly/matrices",
        label="Matrices and vectors",
        source="docs/webassembly/matrices.md",
        lang=:webassembly,
        section=:core,
    ),
    (
        slug="webassembly/operations",
        label="Operations and BLAS",
        source="docs/webassembly/operations.md",
        lang=:webassembly,
        section=:core,
    ),
    (
        slug="webassembly/factorizations",
        label="Dense and sparse factorizations",
        source="docs/webassembly/factorizations.md",
        lang=:webassembly,
        section=:core,
    ),
    (
        slug="webassembly/blas",
        label="Jabr.BLAS",
        source="docs/webassembly/blas.md",
        lang=:webassembly,
        section=:reference,
    ),
    (
        slug="webassembly/numpy",
        label="NumPy-style API",
        source="docs/webassembly/numpy.md",
        lang=:webassembly,
        section=:reference,
    ),
    (
        slug="webassembly/examples",
        label="Full example",
        source="docs/webassembly/examples.md",
        lang=:webassembly,
        section=:example,
    ),
    (
        slug="r/index",
        label="Quick start",
        source="docs/r/index.md",
        lang=:r,
        section=:start,
    ),
    (
        slug="r/matrices",
        label="Matrices and vectors",
        source="docs/r/matrices.md",
        lang=:r,
        section=:core,
    ),
    (
        slug="r/operations",
        label="Operations and workspaces",
        source="docs/r/operations.md",
        lang=:r,
        section=:core,
    ),
    (
        slug="r/factorizations",
        label="Dense and sparse factorizations",
        source="docs/r/factorizations.md",
        lang=:r,
        section=:core,
    ),
    (
        slug="r/blas",
        label="BLAS calls",
        source="docs/r/blas.md",
        lang=:r,
        section=:reference,
    ),
    (
        slug="r/numpy",
        label="NumPy-style API",
        source="docs/r/numpy.md",
        lang=:r,
        section=:reference,
    ),
    (
        slug="r/examples",
        label="Full example",
        source="docs/r/examples.md",
        lang=:r,
        section=:example,
    ),
    (
        slug="go/index",
        label="Quick start",
        source="docs/go/index.md",
        lang=:go,
        section=:start,
    ),
    (
        slug="go/matrices",
        label="Matrices and vectors",
        source="docs/go/matrices.md",
        lang=:go,
        section=:core,
    ),
    (
        slug="go/operations",
        label="Operations and BLAS",
        source="docs/go/operations.md",
        lang=:go,
        section=:core,
    ),
    (
        slug="go/factorizations",
        label="Dense and sparse factorizations",
        source="docs/go/factorizations.md",
        lang=:go,
        section=:core,
    ),
    (
        slug="go/numpy",
        label="NumPy-style API",
        source="docs/go/numpy.md",
        lang=:go,
        section=:reference,
    ),
    (
        slug="go/examples",
        label="Full example",
        source="docs/go/examples.md",
        lang=:go,
        section=:example,
    ),
    (
        slug="rust/index",
        label="Quick start",
        source="docs/rust/index.md",
        lang=:rust,
        section=:start,
    ),
    (
        slug="rust/matrices",
        label="Matrices, views and vectors",
        source="docs/rust/matrices.md",
        lang=:rust,
        section=:core,
    ),
    (
        slug="rust/operations",
        label="Operations and BLAS",
        source="docs/rust/operations.md",
        lang=:rust,
        section=:core,
    ),
    (
        slug="rust/factorizations",
        label="Dense and sparse factorizations",
        source="docs/rust/factorizations.md",
        lang=:rust,
        section=:core,
    ),
    (
        slug="rust/numpy",
        label="NumPy-style API",
        source="docs/rust/numpy.md",
        lang=:rust,
        section=:reference,
    ),
    (
        slug="rust/examples",
        label="Full example",
        source="docs/rust/examples.md",
        lang=:rust,
        section=:example,
    ),
    (
        slug="cpp/index",
        label="Quick start",
        source="docs/cpp/index.md",
        lang=:cpp,
        section=:start,
    ),
    (
        slug="cpp/matrices",
        label="Matrices and vectors",
        source="docs/cpp/matrices.md",
        lang=:cpp,
        section=:core,
    ),
    (
        slug="cpp/operations",
        label="Operations and BLAS",
        source="docs/cpp/operations.md",
        lang=:cpp,
        section=:core,
    ),
    (
        slug="cpp/factorizations",
        label="Dense and sparse factorizations",
        source="docs/cpp/factorizations.md",
        lang=:cpp,
        section=:core,
    ),
    (
        slug="cpp/numpy",
        label="NumPy-style API",
        source="docs/cpp/numpy.md",
        lang=:cpp,
        section=:reference,
    ),
    (
        slug="cpp/examples",
        label="Full example",
        source="docs/cpp/examples.md",
        lang=:cpp,
        section=:example,
    ),
    (
        slug="csharp/index",
        label="Quick start",
        source="docs/csharp/index.md",
        lang=:csharp,
        section=:start,
    ),
    (
        slug="csharp/matrices",
        label="Matrices and vectors",
        source="docs/csharp/matrices.md",
        lang=:csharp,
        section=:core,
    ),
    (
        slug="csharp/operations",
        label="Operations and BLAS",
        source="docs/csharp/operations.md",
        lang=:csharp,
        section=:core,
    ),
    (
        slug="csharp/factorizations",
        label="Dense and sparse factorizations",
        source="docs/csharp/factorizations.md",
        lang=:csharp,
        section=:core,
    ),
    (
        slug="csharp/numpy",
        label="NumPy-style API",
        source="docs/csharp/numpy.md",
        lang=:csharp,
        section=:reference,
    ),
    (
        slug="csharp/examples",
        label="Full example",
        source="docs/csharp/examples.md",
        lang=:csharp,
        section=:example,
    ),
    (
        slug="java/index",
        label="Quick start",
        source="docs/java/index.md",
        lang=:java,
        section=:start,
    ),
    (
        slug="java/matrices",
        label="Matrices and vectors",
        source="docs/java/matrices.md",
        lang=:java,
        section=:core,
    ),
    (
        slug="java/operations",
        label="Operations and BLAS",
        source="docs/java/operations.md",
        lang=:java,
        section=:core,
    ),
    (
        slug="java/factorizations",
        label="Dense and sparse factorizations",
        source="docs/java/factorizations.md",
        lang=:java,
        section=:core,
    ),
    (
        slug="java/numpy",
        label="NumPy-style API",
        source="docs/java/numpy.md",
        lang=:java,
        section=:reference,
    ),
    (
        slug="java/examples",
        label="Full example",
        source="docs/java/examples.md",
        lang=:java,
        section=:example,
    ),
    (
        slug="kotlin/index",
        label="Quick start",
        source="docs/kotlin/index.md",
        lang=:kotlin,
        section=:start,
    ),
    (
        slug="kotlin/matrices",
        label="Matrices and vectors",
        source="docs/kotlin/matrices.md",
        lang=:kotlin,
        section=:core,
    ),
    (
        slug="kotlin/operations",
        label="Operations and BLAS",
        source="docs/kotlin/operations.md",
        lang=:kotlin,
        section=:core,
    ),
    (
        slug="kotlin/factorizations",
        label="Dense and sparse factorizations",
        source="docs/kotlin/factorizations.md",
        lang=:kotlin,
        section=:core,
    ),
    (
        slug="kotlin/numpy",
        label="NumPy-style API",
        source="docs/kotlin/numpy.md",
        lang=:kotlin,
        section=:reference,
    ),
    (
        slug="kotlin/examples",
        label="Full example",
        source="docs/kotlin/examples.md",
        lang=:kotlin,
        section=:example,
    ),
    (
        slug="swift/index",
        label="Quick start",
        source="docs/swift/index.md",
        lang=:swift,
        section=:start,
    ),
    (
        slug="swift/matrices",
        label="Matrices and vectors",
        source="docs/swift/matrices.md",
        lang=:swift,
        section=:core,
    ),
    (
        slug="swift/operations",
        label="Operations and BLAS",
        source="docs/swift/operations.md",
        lang=:swift,
        section=:core,
    ),
    (
        slug="swift/factorizations",
        label="Dense and sparse factorizations",
        source="docs/swift/factorizations.md",
        lang=:swift,
        section=:core,
    ),
    (
        slug="swift/numpy",
        label="NumPy-style API",
        source="docs/swift/numpy.md",
        lang=:swift,
        section=:reference,
    ),
    (
        slug="swift/examples",
        label="Full example",
        source="docs/swift/examples.md",
        lang=:swift,
        section=:example,
    ),
    (
        slug="fortran/index",
        label="Quick start",
        source="docs/fortran/index.md",
        lang=:fortran,
        section=:start,
    ),
    (
        slug="fortran/matrices",
        label="Matrices and vectors",
        source="docs/fortran/matrices.md",
        lang=:fortran,
        section=:core,
    ),
    (
        slug="fortran/operations",
        label="Operations and BLAS",
        source="docs/fortran/operations.md",
        lang=:fortran,
        section=:core,
    ),
    (
        slug="fortran/factorizations",
        label="Dense and sparse factorizations",
        source="docs/fortran/factorizations.md",
        lang=:fortran,
        section=:core,
    ),
    (
        slug="fortran/numpy",
        label="NumPy-style API",
        source="docs/fortran/numpy.md",
        lang=:fortran,
        section=:reference,
    ),
    (
        slug="fortran/examples",
        label="Full example",
        source="docs/fortran/examples.md",
        lang=:fortran,
        section=:example,
    ),
    (
        slug="fsharp/index",
        label="Quick start",
        source="docs/fsharp/index.md",
        lang=:fsharp,
        section=:start,
    ),
    (
        slug="fsharp/matrices",
        label="Matrices and vectors",
        source="docs/fsharp/matrices.md",
        lang=:fsharp,
        section=:core,
    ),
    (
        slug="fsharp/operations",
        label="Operations and BLAS",
        source="docs/fsharp/operations.md",
        lang=:fsharp,
        section=:core,
    ),
    (
        slug="fsharp/factorizations",
        label="Dense and sparse factorizations",
        source="docs/fsharp/factorizations.md",
        lang=:fsharp,
        section=:core,
    ),
    (
        slug="fsharp/numpy",
        label="NumPy-style API",
        source="docs/fsharp/numpy.md",
        lang=:fsharp,
        section=:reference,
    ),
    (
        slug="fsharp/examples",
        label="Full example",
        source="docs/fsharp/examples.md",
        lang=:fsharp,
        section=:example,
    ),
    (
        slug="mojo/index",
        label="Quick start",
        source="docs/mojo/index.md",
        lang=:mojo,
        section=:start,
    ),
    (
        slug="mojo/matrices",
        label="Matrices and vectors",
        source="docs/mojo/matrices.md",
        lang=:mojo,
        section=:core,
    ),
    (
        slug="mojo/operations",
        label="Operations and BLAS",
        source="docs/mojo/operations.md",
        lang=:mojo,
        section=:core,
    ),
    (
        slug="mojo/factorizations",
        label="Dense and sparse factorizations",
        source="docs/mojo/factorizations.md",
        lang=:mojo,
        section=:core,
    ),
    (
        slug="mojo/numpy",
        label="NumPy-style API",
        source="docs/mojo/numpy.md",
        lang=:mojo,
        section=:reference,
    ),
    (
        slug="mojo/examples",
        label="Full example",
        source="docs/mojo/examples.md",
        lang=:mojo,
        section=:example,
    ),
]

# The Go, Rust and C++ guides used to be shared project pages rendered inside
# the Julia tree; old URLs redirect to their own tabs.
const LEGACY_REDIRECTS = [
    ("go", "go/index"),
    ("rust", "rust/index"),
    ("cpp", "cpp/index"),
    ("julia/go", "go/index"),
    ("julia/rust", "rust/index"),
    ("julia/cpp", "cpp/index"),
    ("zig/go", "go/index"),
    ("zig/rust", "rust/index"),
    ("zig/cpp", "cpp/index"),
    ("python/go", "go/index"),
    ("python/rust", "rust/index"),
    ("python/cpp", "cpp/index"),
    ("typescript/go", "go/index"),
    ("typescript/rust", "rust/index"),
    ("typescript/cpp", "cpp/index"),
    ("csharp", "csharp/index"),
    ("java", "java/index"),
    ("swift", "swift/index"),
    ("fortran", "fortran/index"),
    ("fsharp", "fsharp/index"),
    ("mojo", "mojo/index"),
]

# Every rendered page: each shared page once per language, then the guides.
const PAGES = vcat(
    [
        (
            slug="$(lang)/$(sp.name)",
            label=sp.label,
            source=sp.source,
            lang=lang,
            section=sp.section,
        ) for lang in LANGS for sp in SHARED_PAGES
    ],
    GUIDE_PAGES,
)

overview_slug(lang::Symbol) = "$(lang)/overview"

# A Markdown source resolves to the page for the linking page's language
# (shared pages exist in both), else to its only page (a guide page).
const SOURCE_TO_SLUG = Dict(
    (normpath(joinpath(ROOT, page.source)), page.lang) => page.slug for page in PAGES
)
const SOURCE_TO_ANY_SLUG = Dict(
    normpath(joinpath(ROOT, page.source)) => page.slug for page in PAGES
)

function resolve_source(target::String, lang::Symbol)
    return get(SOURCE_TO_SLUG, (target, lang), get(SOURCE_TO_ANY_SLUG, target, nothing))
end

const SECTION_LABELS = Dict(
    :start => "Start here",
    :core => "Core API",
    :reference => "Reference",
    :example => "Example",
)

# When switching language, land on the closest equivalent page: the same
# shared page, or the matching guide page (mapping page names that differ
# between languages, e.g. matrices/arrays and the Julia-only reference pages).
const PYTHON_TARGET_MAP = Dict(
    "matrices" => "arrays",
    "sugar" => "operations",
    "blas" => "operations",
    "low-level" => "operations",
)
const PYTHON_SOURCE_MAP = Dict("arrays" => "matrices")
const TS_TARGET_MAP = Dict(
    "sugar" => "operations",
    "blas" => "operations",
    "low-level" => "operations",
    "arrays" => "matrices",
)
const TS_SOURCE_MAP = Dict("numpy" => "operations")
const R_TARGET_MAP = Dict(
    "arrays" => "matrices",
    "linearalgebra" => "operations",
    "sugar" => "blas",
    "low-level" => "blas",
)
const R_SOURCE_MAP = Dict("blas" => "sugar", "numpy" => "operations")

function switch_target(page, lang::Symbol)
    page.lang === lang && return page.slug
    base = basename(page.slug)
    if lang === :python
        base = get(PYTHON_TARGET_MAP, base, base)
    elseif page.lang === :python
        base = get(PYTHON_SOURCE_MAP, base, base)
    end
    if lang === :typescript
        base = get(TS_TARGET_MAP, base, base)
    elseif page.lang === :typescript
        base = get(TS_SOURCE_MAP, base, base)
    end
    if lang === :r
        base = get(R_TARGET_MAP, base, base)
    elseif page.lang === :r
        base = get(R_SOURCE_MAP, base, base)
    end
    candidate = "$(lang)/$(base)"
    if any(p -> p.slug == candidate, PAGES)
        return candidate
    end
    if lang === :typescript || page.lang === :typescript
        fallback = "$(lang)/operations"
        any(p -> p.slug == fallback, PAGES) && return fallback
    end
    return "$(lang)/index"
end

const CSS = """
/* A technical-book look on a black page: serif prose, a masthead with the
   language tabs and matrix rain, and a numbered contents rail. The page is
   dark for both languages; only the accent colours follow the language. */
:root { color-scheme: dark;
  --paper:#0b0b0d; --paper-2:#151619; --ink:#e9e4d8; --ink-2:#a39d90; --rule:#26282d;
  --accent:#f08a5d; --accent-2:#1d1713; --mast:#121317; --mast-ink:#efe9dc; --mast-dim:#8a8478;
  --code:#151619; --serif:"Iowan Old Style","Charter","Bitstream Charter","Source Serif 4",
  "Source Serif Pro",Georgia,serif; --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",
  "Inter",Helvetica,Arial,sans-serif; --mono:ui-monospace,"JetBrains Mono",SFMono-Regular,
  Consolas,"Liberation Mono",monospace;
  --hl-comment:#8a8478; --hl-string:#9fd39a; --hl-keyword:#f08a5d;
  --hl-type:#e5b567; --hl-fn:#c3a6ff; --hl-number:#7cc4f0;
  --hl-macro:#9fd39a; --hl-variable:#7cc4f0; }
* { box-sizing:border-box; }
html { font-size:110%; scroll-padding-top:1.5rem; }
body { margin:0; background:var(--paper); color:var(--ink);
  font:1.03125rem/1.7 var(--serif); -webkit-font-smoothing:antialiased; }
a { color:var(--accent); text-decoration:underline; text-decoration-thickness:1px;
  text-underline-offset:.18em; text-decoration-color:color-mix(in srgb, var(--accent) 40%, transparent); }
a:hover { text-decoration-color:var(--accent); }

/* Masthead */
.mast { position:relative; overflow:visible; background:var(--mast); color:var(--mast-ink); font-family:var(--sans); }
/* Falling "digital rain" of matrix glyphs (green mixed with the language colour) behind the masthead, with a
   dark radial glow over it so the centred title stays readable. */
.mast-bg { position:absolute; inset:0; width:100%; height:100%; opacity:.55; pointer-events:none; }
.mast::after { content:""; position:absolute; inset:0; pointer-events:none;
  background:radial-gradient(ellipse 42% 75% at 50% 45%, var(--mast) 35%, transparent 100%); }
/* A centred title block: wordmark, description (ending in the GitHub link)
   and the language row. */
.mast-inner { position:relative; z-index:1; max-width:77.5rem; margin:0 auto; padding:1.4rem 2rem 1.25rem;
  display:flex; flex-direction:column; align-items:center; }
.wordmark { display:flex; align-items:baseline; gap:.7rem; color:var(--mast-ink); text-decoration:none; }
.wordmark .glyph { font:600 1.9rem/1 var(--serif); color:var(--rain, var(--accent)); }
.wordmark .name { font:600 1.6rem/1 var(--serif); letter-spacing:.01em; }
.lede { max-width:45rem; text-align:center; text-wrap:balance; margin:.9rem 0 1.1rem; font:1.08rem/1.6 var(--serif); color:var(--mast-ink); opacity:.88; }
.lang-row { position:relative; display:flex; align-items:center; justify-content:center;
  min-height:1.7rem; margin-top:.15rem; }
.lang-label { position:absolute; right:calc(100% + .55rem); top:50%; transform:translateY(-50%);
  white-space:nowrap; font-size:.72rem; font-weight:600; letter-spacing:.14em;
  text-transform:uppercase; color:var(--mast-dim); }
.lang-row.is-stuck .lang-label { display:none; }
.lang-row.is-stuck .lang-select { position:fixed; top:max(1rem, env(safe-area-inset-top));
  left:50%; transform:translateX(-50%); z-index:70; }
.repo { color:var(--mast-ink); white-space:nowrap; font-weight:600;
  text-decoration-color:color-mix(in srgb, var(--mast-ink) 45%, transparent); }
.repo:hover { color:#fff; text-decoration-color:#fff; }
.repo svg { width:.95em; height:.95em; fill:currentColor; vertical-align:-.1em; margin-right:.3em; }
/* Floating language selector: a badge under the masthead at the top right
   with a dropdown menu of language badges and logos. */
.lang-select { position:relative; }
.lang-select > summary { position:relative; list-style:none; display:inline-flex; align-items:center;
  padding:0; border:none; background:none; color:var(--mast-ink); cursor:pointer; }
.lang-select > summary::-webkit-details-marker { display:none; }
.lang-select > summary::marker { content:""; }
.lang-select > summary:hover .lang-badge { filter:brightness(1.08); transform:translateY(-1px); }
.lang-select > summary:focus-visible { outline:2px solid var(--tab); outline-offset:3px;
  border-radius:999px; }
.lang-logo { width:1.05em; height:1.05em; flex:none; display:block; fill:currentColor; }
.lang-logo path { fill:currentColor; }
.lang-chevron { position:absolute; left:calc(100% + .35rem); top:50%; width:0; height:0;
  margin-top:-.19rem; border-left:.28rem solid transparent;
  border-right:.28rem solid transparent; border-top:.38rem solid var(--mast-dim);
  transition:transform .16s ease; }
.lang-select[open] .lang-chevron { transform:rotate(180deg); }
.lang-badge { display:inline-flex; align-items:center; justify-content:center; gap:.4em;
  padding:.28rem .68rem .26rem; border-radius:999px;
  font:700 .82rem/1.15 var(--sans); letter-spacing:.01em; color:#fff; white-space:nowrap;
  background:linear-gradient(180deg, color-mix(in srgb, var(--tab) 84%, #fff 8%),
    color-mix(in srgb, var(--tab) 78%, #000 18%));
  border:1px solid rgba(255,255,255,.16);
  box-shadow:0 .32rem .85rem color-mix(in srgb, var(--tab) 38%, transparent),
    0 .12rem .28rem rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.18);
  text-shadow:0 1px 1px rgba(0,0,0,.28); transition:transform .15s ease, filter .15s ease; }
.lang-menu { position:absolute; z-index:60; top:calc(100% + .45rem); left:50%;
  transform:translateX(-50%); width:max-content; max-width:calc(100vw - 2rem);
  max-height:min(65vh, 26rem); overflow:auto; margin:0; padding:.4rem; list-style:none;
  display:grid; grid-template-columns:repeat(2, minmax(8.5rem, 1fr)); gap:.25rem .3rem;
  background:#181a1f; border:1px solid var(--rule); border-radius:.7rem;
  box-shadow:0 .75rem 2rem rgba(0,0,0,.55); }
.lang-option { display:flex; text-decoration:none; border-radius:.5rem; padding:.18rem; }
.lang-option:hover { background:#24272d; }
.lang-option.active { background:color-mix(in srgb, var(--tab) 20%, #24272d); }
.lang-option .lang-badge { width:100%; }
.tab-julia { --tab:#9461c4; }
.tab-zig { --tab:#ff7a1f; }
.tab-python { --tab:#4b8bbe; }
.tab-r { --tab:#276dc3; }
.tab-typescript { --tab:#3178c6; }
.tab-go { --tab:#00add8; }
.tab-rust { --tab:#dea584; }
.tab-cpp { --tab:#659ad2; }
.tab-csharp { --tab:#512bd4; }
.tab-java { --tab:#ed8b00; }
.tab-swift { --tab:#f05138; }
.tab-fortran { --tab:#734f96; }
.tab-fsharp { --tab:#378bba; }
.tab-mojo { --tab:#ff4c1f; }
.tab-javascript { --tab:#f7df1e; }
.tab-webassembly { --tab:#654ff0; }
.tab-kotlin { --tab:#7f52ff; }

/* Per-language theme: Julia purple, Zig orange, Python blue, TypeScript blue,
   R blue, Go cyan, Rust salmon and C++ blue. Only accents change (links,
   chapter kicker, current page in the contents, callouts); the black
   background is shared. --rain / --rain-head colour the masthead rain. */
body.lang-julia { --accent:#b48ad6; --accent-2:#1e1726; --rain:#8a52c4; --rain-head:#e2ccf7; }
body.lang-zig { --accent:#ff8a3d; --accent-2:#25170e; --rain:#ff7a1f; --rain-head:#ffe3cf; }
body.lang-python { --accent:#7fb3f0; --accent-2:#121b28; --rain:#4b8bbe; --rain-head:#dbeafe; }
body.lang-r { --accent:#7fb0e8; --accent-2:#111a26; --rain:#276dc3; --rain-head:#d9e8fb; }
body.lang-typescript { --accent:#6aa6f0; --accent-2:#101b2b; --rain:#3178c6; --rain-head:#dbeafe; }
body.lang-csharp { --accent:#9b8cff; --accent-2:#151228; --rain:#512bd4; --rain-head:#e4ddff; }
body.lang-java { --accent:#f0a34b; --accent-2:#251a0c; --rain:#ed8b00; --rain-head:#ffe8c7; }
body.lang-swift { --accent:#ff7a66; --accent-2:#261310; --rain:#f05138; --rain-head:#ffd9d1; }
body.lang-fortran { --accent:#b18ad6; --accent-2:#1b1424; --rain:#734f96; --rain-head:#eadcf7; }
body.lang-fsharp { --accent:#6fb7e8; --accent-2:#101b28; --rain:#378bba; --rain-head:#d9efff; }
body.lang-mojo { --accent:#ff7a52; --accent-2:#26120c; --rain:#ff4c1f; --rain-head:#ffe0d5; }
body.lang-javascript { --accent:#f0d84a; --accent-2:#26230c; --rain:#f7df1e; --rain-head:#fff8c7; }
body.lang-webassembly { --accent:#8b7bf5; --accent-2:#151231; --rain:#654ff0; --rain-head:#ded9ff; }
body.lang-kotlin { --accent:#a88cff; --accent-2:#1b1431; --rain:#7f52ff; --rain-head:#e7dcff; }
body.lang-go { --accent:#4cc9f0; --accent-2:#0e2027; --rain:#00add8; --rain-head:#d7f4ff; }
body.lang-rust { --accent:#e6a17d; --accent-2:#261813; --rain:#dea584; --rain-head:#fff0e8; }
body.lang-cpp { --accent:#6aa9e0; --accent-2:#101c2c; --rain:#00599c; --rain-head:#dbeafe; }

/* Page */
/* Contents rail width and its gap to the text; the footer lines up with the text. */
:root { --rail-w:15.625rem; --rail-gap:2rem; }
.page { max-width:77.5rem; margin:0 auto; padding:3rem 2rem 2rem;
  display:grid; grid-template-columns:var(--rail-w) minmax(0,1fr); gap:var(--rail-gap); }
article { min-width:0; max-width:48.75rem; }
.kicker { font:600 .75rem/1 var(--sans); letter-spacing:.14em; text-transform:uppercase;
  color:var(--accent); margin-bottom:.8rem; }
h1,h2,h3,h4 { font-family:var(--serif); font-weight:600; line-height:1.25; color:var(--ink); }
h1 { font-size:2.6rem; margin:0 0 1.5rem; letter-spacing:-.015em; }
h2 { font-size:1.65rem; margin:2.6rem 0 .8rem; padding-top:1.4rem; border-top:1px solid var(--rule); }
h3 { font-size:1.25rem; margin:2rem 0 .5rem; }
h4 { font-size:1.05rem; margin:1.6rem 0 .4rem; }
p, li { hyphens:auto; }
code { font:.82em var(--mono); background:var(--code); padding:.1em .32em; border-radius:.25rem; }
pre { background:var(--code); border-left:3px solid var(--accent); border-radius:0 .375rem .375rem 0;
  padding:1rem 1.2rem; overflow:auto; font-size:.95rem; line-height:1.55; margin:1.4rem 0; }
pre code { background:transparent; padding:0; font-size:.82em; }
table { border-collapse:collapse; width:100%; margin:1.6rem 0; font:.88rem/1.5 var(--sans); }
th, td { text-align:left; }
th { font-weight:600; padding:.5rem .7rem; border-bottom:2px solid var(--ink); }
td { padding:.45rem .7rem; border-bottom:1px solid var(--rule); vertical-align:top; }
blockquote { margin:1.6rem 0; padding:1rem 1.3rem; background:var(--accent-2);
  border-radius:.375rem; font-size:.95rem; }
blockquote p { margin:.25rem 0; }
hr { border:0; border-top:1px solid var(--rule); margin:2.5rem 0; }

/* Contents rail */
.rail { position:sticky; top:1.5rem; align-self:start; max-height:calc(100vh - 3rem);
  overflow:auto; font-family:var(--sans); font-size:1rem; }
.rail summary { display:none; }
.rail h2 { all:unset; display:block; font:600 .78rem/1 var(--sans); letter-spacing:.14em;
  text-transform:uppercase; color:var(--ink-2); margin:0 0 .9rem; }
.rail ol { list-style:none; margin:0; padding:0; }
.rail .grp { font-size:.75rem; letter-spacing:.1em; text-transform:uppercase; color:var(--ink-2);
  margin:1.1rem 0 .35rem; opacity:.8; }
.rail li > a { display:flex; gap:.7rem; padding:.28rem 0; color:var(--ink); text-decoration:none; }
.rail li > a .n { font:500 .85rem/1.75 var(--mono); color:var(--ink-2); min-width:1.6rem; }
.rail li > a:hover { color:var(--accent); }
.rail li.active > a { color:var(--accent); font-weight:600; }
.rail li.active > a .n { color:var(--accent); }
.rail .sections { margin:.15rem 0 .5rem 2.3rem; border-left:1px solid var(--rule);
  padding-right:.75rem; }
.rail .sections a { display:block; padding:.15rem 0 .15rem .8rem; color:var(--ink-2);
  text-decoration:none; font-size:.92rem; overflow-wrap:anywhere; }
.rail .sections a:hover { color:var(--accent); }
.rail .burger { display:none; }
.rail-panel { min-width:0; }

/* Footer */
.foot { max-width:77.5rem; margin:3rem auto 0; padding:0 2rem 3rem; font-family:var(--sans); }
.pager { display:flex; justify-content:space-between; flex-wrap:wrap; gap:1rem; max-width:48.75rem; margin-left:calc(var(--rail-w) + var(--rail-gap)); }
.pager a { display:block; width:fit-content; min-width:11.15rem; max-width:100%; padding:1rem 1.2rem; border:1px solid var(--rule); border-radius:.5rem;
  text-decoration:none; color:var(--ink); background:var(--paper-2); }
.pager a:hover { border-color:var(--accent); }
.pager a small { display:block; font-size:.72rem; letter-spacing:.1em; text-transform:uppercase;
  color:var(--ink-2); margin-bottom:.2rem; }
.pager a span { font:600 1.05rem var(--serif); }
.pager .next { margin-left:auto; text-align:right; }
.colophon { max-width:48.75rem; margin-left:calc(var(--rail-w) + var(--rail-gap)); margin-top:2rem; padding-top:1rem; border-top:1px solid var(--rule);
  display:flex; justify-content:space-between; gap:1rem; flex-wrap:wrap;
  font-size:.8rem; color:var(--ink-2); }
.colophon a { color:var(--ink-2); }

.thread-controls { display:flex; gap:1rem; align-items:center; margin:1rem 0 1.25rem; flex-wrap:wrap;
  font-family:var(--sans); }
.thread-controls label { display:flex; gap:.45rem; align-items:center; font-weight:600; font-size:.88rem; }
.thread-controls select { font:inherit; padding:.35rem .55rem; border-radius:6px; border:1px solid var(--rule);
  background:var(--paper); color:var(--ink); }

@media (max-width: 67.375em) {
  body { font-size:.96875rem; }
  .page { grid-template-columns:1fr; gap:0; padding-top:1.5rem; }
  .pager, .colophon { margin-left:0; }
  .rail { position:fixed; left:max(1rem, env(safe-area-inset-left));
    right:auto; top:max(1rem, env(safe-area-inset-top)); z-index:50; max-height:none;
    overflow:visible; margin:0; padding:0; border:0; background:transparent; }
  .rail summary { display:inline-flex; align-items:center; justify-content:center;
    width:3.1rem; height:3.1rem; padding:0; border:1px solid var(--accent); border-radius:50%;
    background:var(--accent); color:var(--paper); cursor:pointer; list-style:none;
    box-shadow:0 .35rem 1rem rgba(0,0,0,.45); -webkit-tap-highlight-color:transparent; }
  .rail summary::-webkit-details-marker { display:none; }
  .rail summary:hover, .rail summary:focus-visible { filter:brightness(1.08); outline:2px solid var(--ink);
    outline-offset:3px; }
  .rail .rail-label { display:none; }
  .rail .burger { display:inline-flex; flex-direction:column; justify-content:center; gap:.24rem;
    width:1.15rem; height:.95rem; flex:none; }
  .rail .burger span { display:block; width:100%; height:2px; border-radius:2px;
    background:currentColor; transition:transform .18s ease, opacity .18s ease; }
  .rail[open] .burger span:nth-child(1) { transform:translateY(.36rem) rotate(45deg); }
  .rail[open] .burger span:nth-child(2) { opacity:0; }
  .rail[open] .burger span:nth-child(3) { transform:translateY(-.36rem) rotate(-45deg); }
  .rail-panel { position:absolute; left:0; right:auto; top:calc(100% + .65rem);
    width:min(20rem, calc(100vw - 2rem)); max-height:min(70vh, 34rem); overflow:auto;
    overscroll-behavior:contain; padding:.9rem 1rem 1rem; border:1px solid var(--rule);
    border-radius:.5rem; background:var(--paper); box-shadow:0 .75rem 2rem rgba(0,0,0,.45); }
  .rail h2 { display:none; }
  .lede { font-size:.95rem; }
  .lang-row { flex-direction:column; gap:.35rem; }
  .lang-label { position:static; transform:none; font-size:.64rem; letter-spacing:.1em; }
  .lang-menu { grid-template-columns:1fr; }
  .mast-inner, .page, .foot { padding-left:1.1rem; padding-right:1.1rem; }
  h1 { font-size:2rem; }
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
    return replace(
        html,
        r"href=\"([^\"]+)\"" => function (m)
            mm = match(r"href=\"([^\"]+)\"", m)
            mm === nothing && return m
            href = mm.captures[1]
            (
                startswith(href, "http://") ||
                startswith(href, "https://") ||
                startswith(href, "mailto:") ||
                startswith(href, "#") ||
                startswith(href, "/")
            ) && return m
            parts = split(href, "#"; limit=2)
            path = String(parts[1])
            frag = length(parts) == 2 ? String(parts[2]) : ""
            source_file = normpath(joinpath(ROOT, page.source))
            target = normpath(joinpath(dirname(source_file), path))
            if !endswith(path, ".md")
                # Repository files outside docs/ (LICENSE, sources) are not
                # part of the site: link to them on GitHub instead.
                rel = relpath(target, ROOT)
                (isfile(target) && !startswith(rel, "..") && !startswith(rel, "docs/")) || return m
                return "href=\"$(SOURCE_URL)/blob/$(SOURCE_BRANCH)/$(rel)\""
            end
            slug = resolve_source(target, page.lang)
            slug === nothing && return m
            new_href = rel_href(page.slug, slug) * (isempty(frag) ? "" : "#" * frag)
            return "href=\"" * new_href * "\""
        end,
    )
end

# GitHub-style heading ids, so `page.md#some-heading` links work on the site
# as they do on GitHub: lowercase text, punctuation dropped, spaces to
# hyphens, and `-1`, `-2`, ... suffixes for repeated headings.
function add_heading_ids(html::String)
    seen = Dict{String,Int}()
    return replace(
        html,
        r"<h([1-6])>(.*?)</h\1>"s => function (m)
            mm = match(r"<h([1-6])>(.*?)</h\1>"s, m)
            level, inner = mm.captures
            text = replace(inner, r"<[^>]+>" => "")
            text = replace(
                text,
                "&amp;" => "&",
                "&lt;" => "<",
                "&gt;" => ">",
                "&#39;" => "'",
                "&quot;" => "\"",
            )
            # Markdown.jl escapes some punctuation numerically (`(` is `&#40;`).
            text = replace(
                text, r"&#(\d+);" => e -> string(Char(parse(Int, e[3:(end - 1)])))
            )
            slug = lowercase(text)
            slug = replace(slug, r"[^\p{L}\p{N}\s_-]" => "")
            slug = replace(strip(slug), r"\s" => "-")
            n = get(seen, slug, 0)
            seen[slug] = n + 1
            id = n == 0 ? slug : "$(slug)-$(n)"
            return "<h$(level) id=\"$(id)\">$(inner)</h$(level)>"
        end,
    )
end

function page_title(html::String, fallback::String)
    m = match(r"<h1>(.*?)</h1>"s, html)
    m === nothing && return fallback
    t = replace(m.captures[1], r"<[^>]+>" => "")
    t = replace(
        t, "&amp;" => "&", "&lt;" => "<", "&gt;" => ">", "&#39;" => "'", "&quot;" => "\""
    )
    return strip(t)
end

const SOURCE_URL = "https://github.com/mohdibntarek/Jabr"
const SOURCE_BRANCH = "main"

# Umami analytics (https://umami.is): set JABR_UMAMI_ID to the website ID to add
# the tracking script to every page; JABR_UMAMI_SRC overrides the script URL
# (Umami Cloud by default). Unset (local builds, PR previews): no script.
const UMAMI_ID = get(ENV, "JABR_UMAMI_ID", "")
const UMAMI_SRC = get(ENV, "JABR_UMAMI_SRC", "https://cloud.umami.is/script.js")
occursin(r"^[0-9A-Za-z-]*$", UMAMI_ID) ||
    error("JABR_UMAMI_ID must be an Umami website ID (letters, digits, '-')")
const UMAMI_TAG = if isempty(UMAMI_ID)
    ""
else
    "<script defer src=\"$(UMAMI_SRC)\" data-website-id=\"$(UMAMI_ID)\"></script>\n"
end

const GITHUB_ICON = """<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>"""

# Reading order within a language: the overview, then the guide (numbered
# chapters 01, 02, ...); the project reference pages are appendices A, B, ...
function chapters(lang::Symbol)
    main = vcat(
        [p for p in PAGES if p.lang === lang && p.section === :home],
        [p for p in GUIDE_PAGES if p.lang === lang],
    )
    appendix = [p for p in PAGES if p.lang === lang && p.section === :project]
    numbered = [(page=p, num=lpad(i, 2, '0')) for (i, p) in enumerate(main)]
    lettered = [(page=p, num=string('A' + i - 1)) for (i, p) in enumerate(appendix)]
    return numbered, lettered
end

function chapter_of(page)
    numbered, lettered = chapters(page.lang)
    for c in numbered
        c.page.slug == page.slug && return "Chapter $(c.num)"
    end
    for c in lettered
        c.page.slug == page.slug && return "Appendix $(c.num)"
    end
    return ""
end

# The single language switch: masthead dropdown. Each option jumps to the
# counterpart of the current page in that language and carries its language
# badge.
function render_language_selector(page)
    items = String[]
    for lang in LANGS
        name = LANG_NAMES[lang]
        href = rel_href(page.slug, switch_target(page, lang))
        if page.lang === lang
            push!(
                items,
                "<li><a href=\"$(href)\" class=\"lang-option tab-$(lang) active\" aria-current=\"true\"><span class=\"lang-badge\">$(lang_logo(lang))$(name)</span></a></li>",
            )
        else
            push!(
                items,
                "<li><a href=\"$(href)\" class=\"lang-option tab-$(lang)\" title=\"Read this in the $(name) docs\"><span class=\"lang-badge\">$(lang_logo(lang))$(name)</span></a></li>",
            )
        end
    end
    current = LANG_NAMES[page.lang]
    return """
<details class="lang-select tab-$(page.lang)">
<summary aria-label="Choose your language (current: $(current))"><span class="lang-badge">$(lang_logo(page.lang))$(current)</span><span class="lang-chevron" aria-hidden="true"></span></summary>
<ul class="lang-menu">
$(join(items, "\n"))
</ul>
</details>"""
end

# One-line description of Jabr, shown in the masthead above the language tabs.
const LEDE =
    "A self-contained matrix algebra library, implemented independently in " *
    "Julia and Zig with Python, R, TypeScript/JavaScript, Go, Rust and C++ bindings."

function render_mast(page)
    return """
<header class="mast"><canvas class="mast-bg" aria-hidden="true"></canvas><div class="mast-inner">
<a class="wordmark" href="$(rel_href(page.slug, overview_slug(page.lang)))"><span class="glyph">جبر</span><span class="name">Jabr</span></a>
<p class="lede">$(LEDE) <a class="repo" href="$(SOURCE_URL)">$(GITHUB_ICON)Source on GitHub</a></p>
<div class="lang-row"><span class="lang-label">Choose your language</span>
$(render_language_selector(page))
</div>
</div></header>"""
end

# The page's h2 headings, nested under the current chapter in the rail.
function page_sections(body::String)
    return [
        (id=m.captures[1], html=m.captures[2]) for
        m in eachmatch(r"<h2 id=\"([^\"]*)\">(.*?)</h2>"s, body)
    ]
end

function rail_item(page, c, sections)
    active = c.page.slug == page.slug
    li =
        "<li$(active ? " class=\"active\"" : "")><a href=\"$(rel_href(page.slug, c.page.slug))\"" *
        "$(active ? " aria-current=\"page\"" : "")><span class=\"n\">$(c.num)</span>" *
        "<span>$(c.page.label)</span></a>"
    if active && length(sections) >= 2
        li *=
            "<div class=\"sections\">" *
            join(("<a href=\"#$(s.id)\">$(s.html)</a>" for s in sections)) *
            "</div>"
    end
    return li * "</li>"
end

# Contents rail: every chapter in reading order, guide-section group labels,
# and the current page's sections. A <details> so it folds away on phones.
function render_rail(page, body::String)
    numbered, lettered = chapters(page.lang)
    sections = page_sections(body)
    parts = String[
        "<details class=\"rail\" open><summary aria-label=\"Contents\"><span class=\"burger\" aria-hidden=\"true\"><span></span><span></span><span></span></span><span class=\"rail-label\">Contents</span></summary>",
        "<div class=\"rail-panel\">",
        "<h2>$(LANG_NAMES[page.lang]) contents</h2><ol>",
    ]
    current_section = nothing
    for c in numbered
        sec = c.page.section
        if sec != current_section
            current_section = sec
            haskey(SECTION_LABELS, sec) &&
                sec !== :start &&
                push!(parts, "<li class=\"grp\">$(SECTION_LABELS[sec])</li>")
        end
        push!(parts, rail_item(page, c, sections))
    end
    push!(parts, "<li class=\"grp\">Appendix: project reference</li>")
    for c in lettered
        push!(parts, rail_item(page, c, sections))
    end
    push!(parts, "</ol></div></details>")
    return join(parts, "\n")
end

# Previous/next through the numbered chapters; appendices stand alone.
function render_pager(page)
    numbered, _ = chapters(page.lang)
    idx = findfirst(c -> c.page.slug == page.slug, numbered)
    idx === nothing && return ""
    parts = String["<nav class=\"pager\" aria-label=\"Chapters\">"]
    if idx > 1
        c = numbered[idx - 1]
        push!(
            parts,
            "<a class=\"prev\" href=\"$(rel_href(page.slug, c.page.slug))\"><small>← Previous · $(c.num)</small><span>$(c.page.label)</span></a>",
        )
    end
    if idx < length(numbered)
        c = numbered[idx + 1]
        push!(
            parts,
            "<a class=\"next\" href=\"$(rel_href(page.slug, c.page.slug))\"><small>Next · $(c.num) →</small><span>$(c.page.label)</span></a>",
        )
    end
    push!(parts, "</nav>")
    return join(parts, "\n")
end

# Digital rain on the masthead canvas: columns of matrix glyphs falling at
# their own speeds, a bright head glyph (--rain-head) and a fading trail; half
# the columns are classic Matrix green and half the language colour (--rain). ~20 fps,
# paused in background tabs (requestAnimationFrame); one still frame when the
# reader prefers reduced motion.
const RAIN_JS = raw"""<script>
(function () {
  const c = document.querySelector(".mast-bg");
  if (!c || !c.getContext) return;
  const ctx = c.getContext("2d");
  const glyphs = "0123456789012345678901234567890.+-×=λΣ∂√[]()";
  const bg = getComputedStyle(document.documentElement).getPropertyValue("--mast").trim() || "#17191d";
  const css = getComputedStyle(document.body);
  // Each column falls in either the classic Matrix green or the language colour.
  const palette = ["#22e36b", css.getPropertyValue("--rain").trim() || "#22e36b"];
  const head = css.getPropertyValue("--rain-head").trim() || "#d8ffe4";
  const fs = 16.5;
  let w = 0, h = 0, drops = [], speeds = [], colors = [], last = 0;
  const pick = () => glyphs[Math.floor(Math.random() * glyphs.length)];
  function resize() {
    const dpr = window.devicePixelRatio || 1;
    w = c.clientWidth; h = c.clientHeight;
    c.width = w * dpr; c.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.font = fs + "px ui-monospace, monospace";
    ctx.textBaseline = "top";
    const n = Math.ceil(w / fs);
    drops = Array.from({ length: n }, () => Math.random() * -h / fs);
    speeds = Array.from({ length: n }, () => 0.35 + Math.random() * 0.65);
    colors = Array.from({ length: n }, () => palette[Math.random() < 0.5 ? 0 : 1]);
    ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);
  }
  function step() {
    ctx.globalAlpha = 0.09; ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);
    ctx.globalAlpha = 1;
    for (let i = 0; i < drops.length; i++) {
      const prev = Math.floor(drops[i]);
      drops[i] += speeds[i];
      const row = Math.floor(drops[i]);
      if (row === prev) continue;
      const x = i * fs;
      if (prev >= 0) {            // settle the old head into the green trail
        ctx.fillStyle = bg; ctx.fillRect(x, prev * fs, fs, fs);
        ctx.fillStyle = colors[i]; ctx.fillText(pick(), x, prev * fs);
      }
      if (row >= 0) { ctx.fillStyle = head; ctx.fillText(pick(), x, row * fs); }
      if (row * fs > h && Math.random() > 0.95) drops[i] = Math.random() * -8;
    }
  }
  function frame(t) {
    if (t - last > 50) { step(); last = t; }
    requestAnimationFrame(frame);
  }
  resize();
  let timer;
  addEventListener("resize", () => { clearTimeout(timer); timer = setTimeout(resize, 150); });
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    for (let k = 0; k < 120; k++) step();
  } else {
    requestAnimationFrame(frame);
  }
})();
</script>"""

const RAIL_JS = raw"""<script>
(function() {
  const rail = document.querySelector("details.rail");
  if (!rail) return;
  const mobile = matchMedia("(max-width: 67.375em)");
  if (mobile.matches) rail.open = false;
  // Only collapse the rail on narrow screens, where it is a floating menu.
  // On desktop it is the always-visible sidebar; clicks in the article or TOC
  // must not set details.open=false (which hides the sidebar entirely).
  const close = () => { if (mobile.matches) rail.open = false; };
  document.addEventListener("click", (event) => {
    if (rail.open && !rail.contains(event.target)) close();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && rail.open) { close(); rail.querySelector("summary")?.focus(); }
  });
  rail.querySelectorAll(".rail-panel a").forEach((link) => link.addEventListener("click", close));
  const sync = () => { rail.open = !mobile.matches; };
  if (mobile.addEventListener) mobile.addEventListener("change", sync);
  else if (mobile.addListener) mobile.addListener(sync);
})();
</script>"""

heading_text(h::Markdown.Header) = strip(Markdown.plain(Markdown.Paragraph(h.text)))

header_level(b) = b isa Markdown.Header ? typeof(b).parameters[1] : nothing

# docs/index.md is language-neutral (it is also read on GitHub), so it lists
# all guides. On the site the overview lives inside one language's tab, where
# that choice is already made: drop the other languages' sections (headings
# named after any language in LANGS, at any level, up to the next heading at
# the same or higher level). A "## Choose your language" wrapper, if present,
# becomes "## Where to start" without its intro or the current language's own
# sub-heading. The masthead links the repository, so a "Source code:" line goes.
function tailor_overview!(md::Markdown.MD, lang::Symbol)
    blocks = md.content
    name = LANG_NAMES[lang]
    others = [LANG_NAMES[l] for l in LANGS if l !== lang]
    named(b, text) = header_level(b) !== nothing && heading_text(b) == text
    function section_end(i)
        lvl = header_level(blocks[i])
        j = findnext(b -> (l=header_level(b); l !== nothing && l <= lvl), blocks, i + 1)
        return something(j, length(blocks) + 1)
    end
    ranges = Tuple{Int,Int}[]
    for other in others
        j = findfirst(b -> named(b, other), blocks)
        j === nothing && error("docs/index.md: expected a \"$(other)\" section heading")
        push!(ranges, (j, section_end(j) - 1))
    end
    for (a, b) in sort!(ranges; by=first, rev=true)
        deleteat!(blocks, a:b)
    end
    i = findfirst(b -> named(b, name), blocks)
    i === nothing && error("docs/index.md: expected a \"$(name)\" section heading")
    c = findfirst(
        b -> header_level(b) == 2 && heading_text(b) == "Choose your language", blocks
    )
    if c !== nothing
        i = findfirst(b -> named(b, name), blocks)
        # Drop the intro and the language's own heading; its content moves up.
        deleteat!(blocks, vcat((c + 1):(i - 1), [i]))
        blocks[c] = Markdown.Header{2}(Any["Where to start"])
    end
    filter!(
        b -> !(
            b isa Markdown.Paragraph &&
            startswith(strip(Markdown.plain(b)), "Source code:")
        ),
        blocks,
    )
    return md
end

const BENCH_SUMMARY = joinpath(ROOT, "benchmark", "compare", "results", "summary.json")
const LANG_JS = raw"""<script>
(function() {
  const select = document.querySelector(".lang-select");
  const holder = document.querySelector(".lang-row");
  if (!select) return;
  if (holder) {
    let anchorTop = 0;
    const measure = () => {
      anchorTop = holder.getBoundingClientRect().top + window.scrollY;
    };
    const update = () => {
      if (!anchorTop) measure();
      holder.classList.toggle("is-stuck", anchorTop - window.scrollY <= 16);
    };
    update();
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", () => {
      anchorTop = 0;
      update();
    });
  }
  document.addEventListener("click", (event) => {
    if (select.open && !select.contains(event.target)) select.open = false;
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && select.open) {
      select.open = false;
      const summary = select.querySelector("summary");
      if (summary) summary.focus();
    }
  });
})();
</script>"""

const BENCH_WIDGET_JS = joinpath(@__DIR__, "bench_widget.js")
const BENCH_WIDGET_CSS = """
#bench-widget { position:relative; margin:1.4rem 0 2rem; padding:1rem 1.1rem 0.6rem; background:var(--paper-2);
  border:1px solid var(--rule); border-radius:8px; font-family:system-ui,-apple-system,'Segoe UI',sans-serif; }
#bench-widget .bw-controls { display:flex; flex-wrap:wrap; gap:0.6rem 1.2rem; margin-bottom:0.8rem; }
#bench-widget .bw-group { display:flex; align-items:center; gap:0.25rem; }
#bench-widget .bw-label { color:var(--ink-2); font-size:0.8rem; margin-right:0.3rem; }
#bench-widget button { font:inherit; font-size:0.8rem; padding:0.2rem 0.6rem; border-radius:6px; cursor:pointer;
  color:var(--ink-2); background:transparent; border:1px solid var(--rule); }
#bench-widget button[aria-checked="true"] { color:var(--paper); background:var(--ink); border-color:var(--ink); }
#bench-widget .bw-h { margin:0.9rem 0 0.4rem; font-size:0.9rem; color:var(--ink); }
#bench-widget .bw-row { display:grid; grid-template-columns:11rem 1fr 5.5rem; align-items:center; height:1.55rem; }
#bench-widget .bw-row:focus { outline:1px solid var(--ink-2); outline-offset:1px; }
#bench-widget .bw-name { text-align:right; padding-right:0.6rem; font-size:0.82rem; color:var(--ink);
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
#bench-widget .bw-subject .bw-name, #bench-widget th.bw-subject { font-weight:650; }
#bench-widget .bw-track { position:relative; height:100%; }
#bench-widget .bw-grid { position:absolute; top:0; bottom:0; width:1px; background:#303030; }
#bench-widget .bw-grid.bw-one { background:#5a5a5a; }
#bench-widget .bw-bar { position:absolute; top:22%; height:56%; border-radius:3px; }
#bench-widget .bw-val { padding-left:0.5rem; font-size:0.78rem; color:var(--ink-2); font-variant-numeric:tabular-nums; }
#bench-widget .bw-val small { color:#6f6a60; }
#bench-widget .bw-axis { height:1.2rem; }
#bench-widget .bw-tick { position:absolute; transform:translateX(-50%); font-size:0.7rem; color:var(--ink-2); }
#bench-widget .bw-heat-wrap { overflow-x:auto; }
#bench-widget table.bw-heat { border-collapse:separate; border-spacing:2px; font-size:0.78rem; margin:0; width:auto; }
#bench-widget .bw-heat th { font-weight:500; color:var(--ink-2); padding:0.15rem 0.4rem; white-space:nowrap; border:0; background:none; }
#bench-widget .bw-heat tbody th { text-align:right; color:var(--ink); }
#bench-widget .bw-heat td { min-width:3.6rem; text-align:center; color:#efefef; padding:0.25rem 0.3rem;
  border:0; border-radius:3px; font-variant-numeric:tabular-nums; }
#bench-widget .bw-heat td.bw-na { background:none; color:#55524c; }
#bench-widget .bw-swatch { display:inline-block; width:0.6rem; height:0.6rem; border-radius:2px; margin-right:0.4rem; }
#bench-widget select { font:inherit; font-size:0.8rem; padding:0.2rem 0.4rem; border-radius:6px; color:var(--ink);
  background:var(--paper); border:1px solid var(--rule); max-width:18rem; }
#bench-widget .bw-run { font-size:0.75rem; color:var(--ink-2); margin:0 0 0.4rem; }
#bench-widget .bw-run a { color:var(--ink-2); }
#bench-widget .bw-run-line { display:block; }
#bench-widget .bw-run-line b { font-weight:600; color:var(--ink); }
#bench-widget .bw-note { font-size:0.75rem; color:var(--ink-2); margin:0.8rem 0 0.4rem; }
#bench-widget .bw-tip { display:none; position:absolute; z-index:5; pointer-events:none; max-width:22rem;
  background:#0b0b0d; color:var(--ink); border:1px solid var(--rule); border-radius:6px; padding:0.45rem 0.6rem;
  font-size:0.76rem; line-height:1.45; box-shadow:0 4px 14px rgba(0,0,0,0.5); }
@media (max-width: 640px) { #bench-widget .bw-row { grid-template-columns:7.5rem 1fr 4.6rem; } }
"""

# The Markdown renderer escapes brackets.
const BENCH_PLACEHOLDER = "<p>&#91;&#91;benchmark-widget&#93;&#93;</p>"

# Replace the `[[benchmark-widget]]` placeholder paragraph with the interactive
# summary (data from benchmark/compare/summarize.jl, inlined).
function embed_bench_widget(body)
    occursin(BENCH_PLACEHOLDER, body) || return body
    isfile(BENCH_SUMMARY) ||
        error("missing $(BENCH_SUMMARY); run benchmark/compare/summarize.jl")
    json = replace(strip(read(BENCH_SUMMARY, String)), "</" => "<\\/")
    widget = """
<style>$(BENCH_WIDGET_CSS)</style>
<div id="bench-widget"></div>
<script>window.JABR_BENCH = $(json);</script>
<script>$(read(BENCH_WIDGET_JS, String))</script>
"""
    return replace(body, BENCH_PLACEHOLDER => widget)
end

function render_page(page)
    source = joinpath(ROOT, page.source)
    md = Markdown.parse(read(source, String))
    page.section === :home && tailor_overview!(md, page.lang)
    body = sprint(io -> show(io, MIME("text/html"), md))
    body = add_heading_ids(highlight_code_blocks(rewrite_links(body, page)))
    ptitle = page_title(body, page.label)
    extra = basename(page.slug) == "benchmarking" ? BENCH_JS : ""
    body = embed_bench_widget(body)
    edit_url = "$(SOURCE_URL)/blob/$(SOURCE_BRANCH)/$(page.source)"
    return """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$(ptitle) — Jabr docs</title>
$(UMAMI_TAG)<style>$(CSS)$(HIGHLIGHT_CSS)</style>
</head>
<body class="lang-$(page.lang)">
$(render_mast(page))
<div class="page">
$(render_rail(page, body))
<article>
<div class="kicker">$(LANG_NAMES[page.lang]) · $(chapter_of(page))</div>
$(body)
$(extra)
</article>
</div>
<footer class="foot">
$(render_pager(page))
<div class="colophon"><a href="$(edit_url)">View this page's source on GitHub ↗</a></div>
</footer>
$(RAIN_JS)
$(RAIL_JS)
$(LANG_JS)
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
    redirects = vcat(
        [(sp.old, "julia/$(sp.name)") for sp in SHARED_PAGES], LEGACY_REDIRECTS
    )
    for (old, slug) in redirects
        target = rel_href(old, slug)
        write(
            joinpath(OUT, old * ".html"),
            """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0; url=$(target)">
<link rel="canonical" href="$(target)">
<title>Jabr docs</title>
<script>location.replace("$(target)" + location.hash);</script>
</head>
<body><p>Moved to <a href="$(target)">$(target)</a>.</p></body>
</html>
""",
        )
    end
    println("Rendered $(length(PAGES)) pages to $OUT")
    println("Open: file://$(joinpath(OUT, "index.html"))")
    return nothing
end

main()
