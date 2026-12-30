# Minimal build-time syntax highlighter for the docs (no dependencies, no
# client-side JavaScript). Included by scripts/build_docs.jl.
#
# `highlight_code_blocks(html)` rewrites every
# `<pre><code class="language-L">…</code></pre>` emitted by the Markdown stdlib
# for a supported language L (julia, zig, go, rust, cpp, python, r, csharp, java,
# swift, fortran, fsharp, mojo, sh/bash/shell, toml) into tokens wrapped in `<span class="hl-…">`. Other
# blocks are left untouched.

const _JULIA_KEYWORDS = Set(split("""
    abstract baremodule begin break catch const continue do else elseif end
    export false finally for function global if import in isa let local macro
    module mutable outer primitive public quote return struct true try type
    using where while nothing missing"""))

const _ZIG_KEYWORDS = Set(split("""
    addrspace align allowzero and anyframe anytype asm break callconv catch
    comptime const continue defer else enum errdefer error export extern false
    fn for if inline linksection noalias noinline nosuspend null opaque or
    orelse packed pub resume return struct suspend switch test threadlocal true
    try undefined union unreachable usingnamespace var volatile while"""))

const _ZIG_TYPES = Set(split("""
    anyerror anyopaque bool c_int c_long c_uint c_ulong comptime_float
    comptime_int f16 f32 f64 f80 f128 i8 i16 i32 i64 i128 isize noreturn type
    u1 u8 u16 u32 u64 u128 usize void"""))

const _PYTHON_KEYWORDS = Set(split("""
    and as assert async await break class continue def del elif else except
    False finally for from global if import in is lambda None nonlocal not or
    pass raise return True try while with yield"""))

const _PYTHON_BUILTINS = Set(split("""
    abs all any bool bytes callable chr complex dict enumerate filter float
    format frozenset getattr hasattr hash help hex id input int isinstance
    issubclass iter len list map max min next object oct open ord pow print
    property range repr reversed round set setattr slice sorted str sum super
    tuple type vars zip"""))

const _TS_KEYWORDS = Set(split("""
    abstract any as asserts async await boolean break case catch class const
    constructor continue debugger declare default delete do else enum export
    extends false finally for from function get if implements import in infer
    instanceof interface is keyof let module namespace never new null number
    object of override private protected public readonly require return set
    static string super switch symbol this throw true try type typeof undefined
    unique unknown var void while with yield"""))

const _TS_BUILTINS = Set(split("""
    Array ArrayBuffer BigInt BigInt64Array BigUint64Array Boolean Date Deno
    Error Float32Array Float64Array Int32Array JSON Map Math Number Object
    Promise RangeError RegExp Response Set String Symbol TextDecoder TextEncoder
    TypeError URL Uint8Array WebAssembly WeakMap WeakSet Bun console document
    fetch globalThis navigator process window"""))

const _GO_KEYWORDS = Set(split("""
    break case chan const continue default defer else fallthrough for func go
    goto if import interface map package range return select struct switch type
    var true false nil iota"""))

const _RUST_KEYWORDS = Set(split("""
    as async await break const continue crate dyn else enum extern false fn for
    if impl in let loop match mod move mut pub ref return self Self static
    struct super trait true type unsafe use where while"""))

const _CPP_KEYWORDS = Set(split("""
    alignas alignof and asm auto bool break case catch char class const
    constexpr const_cast continue decltype default delete do double dynamic_cast
    else enum explicit export extern false float for friend goto if inline int
    long mutable namespace new noexcept nullptr operator private protected public
    register reinterpret_cast return short signed sizeof static static_assert
    static_cast struct switch template this throw true try typedef typeid
    typename union unsigned using virtual void volatile while"""))

const _R_KEYWORDS = Set(split("""
    break else FALSE for function if in Inf NA NaN next NULL repeat return TRUE
    while library require"""))

const _CSHARP_KEYWORDS = Set(split("""
    abstract as async await base bool break byte case catch char checked class
    const continue decimal default delegate do double else enum event explicit
    extern false finally fixed float for foreach goto if implicit in int
    interface internal is lock long namespace new null object operator out
    override params private protected public readonly ref return sbyte sealed
    short sizeof stackalloc static string struct switch this throw true try
    typeof uint ulong unchecked unsafe ushort using var virtual void volatile
    while yield"""))

const _JAVA_KEYWORDS = Set(split("""
    abstract assert boolean break byte case catch char class const continue
    default do double else enum extends false final finally float for goto if
    implements import instanceof int interface long native new null package
    private protected public return short static strictfp super switch
    synchronized this throw throws transient true try var void volatile while"""))

const _SWIFT_KEYWORDS = Set(split("""
    actor any as associatedtype async await break case catch class continue
    convenience default defer deinit do else enum extension fallthrough false
    fileprivate final for func get guard if import in init inout internal is
    lazy let mutating nonisolated nil nonmutating open operator optional
    override package private protocol public repeat required rethrows return
    self Self set some static struct subscript super switch throw throws true
    try typealias unowned var weak where while"""))

const _FORTRAN_KEYWORDS = Set(split("""
    allocate allocatable array associate backspace bind block call case
    character class close common complex contains continue cycle data
    deallocate default dimension do double else elseif end endif entry
    equivalence exit external final flush format function generic goto if
    implicit import in include inquire integer intent interface intrinsic kind
    logical module namelist none nullify only open operator optional out
    parameter pause pointer precision print private procedure program public
    pure read real recursive result return save select sequence stop
    subroutine target then type use value volatile where while write"""))

const _FSHARP_KEYWORDS = Set(split("""
    abstract and as assert base begin class default delegate do done downcast
    downto elif else end exception extern false finally fixed for fun function
    global if in inherit inline interface internal lazy let match member module
    mutable namespace new not null of open or override private public rec
    return select static struct then to true try type upcast use val void when
    while with yield"""))

const _SH_KEYWORDS = Set(split("""
    case do done elif else esac export fi for function if in then until while"""))

# Each language is an ordered list of (class, regex) rules; at every position
# the first rule matching there wins. `nothing` as class means "emit as-is".
const _IDENT = raw"[A-Za-z_][A-Za-z0-9_!]*"

const _RULES = Dict{String,Vector{Tuple{Union{Nothing,String},Regex}}}(
    "julia" => [
        ("comment", r"#=[\s\S]*?=#"),
        ("comment", r"#[^\n]*"),
        ("string", r"\"\"\"[\s\S]*?\"\"\""),
        ("string", r"\"(?:\\.|[^\"\\])*\""),
        ("string", r"'(?:\\.|[^'\\])'"),
        ("macro", Regex("@" * _IDENT)),
        ("number", r"\b(?:0x[0-9a-fA-F_]+|\d[\d_]*(?:\.\d+)?(?:[eEf][+-]?\d+)?)\b"),
        ("ident", Regex(_IDENT)),
    ],
    "zig" => [
        ("comment", r"//[^\n]*"),
        ("string", r"\\\\[^\n]*"),
        ("string", r"\"(?:\\.|[^\"\\])*\""),
        ("string", r"'(?:\\.|[^'\\])+'"),
        ("builtin", r"@[A-Za-z_][A-Za-z0-9_]*"),
        ("number", r"\b(?:0x[0-9a-fA-F_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)\b"),
        ("ident", r"[A-Za-z_][A-Za-z0-9_]*"),
    ],
    "go" => [
        ("comment", r"//[^\n]*"),
        ("comment", r"/\*[\s\S]*?\*/"),
        ("string", r"`[^`]*`"),
        ("string", r"\"(?:\\.|[^\"\\])*\""),
        ("string", r"'(?:\\.|[^'\\])'"),
        ("number", r"\b(?:0x[0-9a-fA-F_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)\b"),
        ("ident", r"[A-Za-z_][A-Za-z0-9_]*"),
    ],
    "rust" => [
        ("comment", r"//[^\n]*"),
        ("comment", r"/\*[\s\S]*?\*/"),
        ("string", r"\"(?:\\.|[^\"\\])*\""),
        ("string", r"'(?:\\.|[^'\\])'"),
        ("number", r"\b(?:0x[0-9a-fA-F_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)\b"),
        ("ident", r"[A-Za-z_][A-Za-z0-9_!]*"),
    ],
    "cpp" => [
        ("comment", r"//[^\n]*"),
        ("comment", r"/\*[\s\S]*?\*/"),
        ("macro", r"^\s*#[^\n]*"m),
        ("string", r"\"(?:\\.|[^\"\\])*\""),
        ("string", r"'(?:\\.|[^'\\])'"),
        ("number", r"\b(?:0x[0-9a-fA-F_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)\b"),
        ("ident", r"[A-Za-z_][A-Za-z0-9_]*"),
    ],
    "python" => [
        ("comment", r"#[^\n]*"),
        ("string", r"(?:\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?''')"),
        ("string", r"(?:\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"),
        ("builtin", r"@[A-Za-z_][A-Za-z0-9_.]*"),
        (
            "number",
            r"\b(?:0x[0-9a-fA-F_]+|0o[0-7_]+|0b[01_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?[jJ]?)\b",
        ),
        ("ident", r"[A-Za-z_][A-Za-z0-9_]*"),
    ],
    "typescript" => [
        ("comment", r"//[^\n]*"),
        ("comment", r"/\*[\s\S]*?\*/"),
        ("string", r"`(?:\\.|[^`\\])*`"),
        ("string", r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'"),
        (
            "number",
            r"\b(?:0x[0-9a-fA-F_]+|0b[01_]+|0o[0-7_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?n?)\b",
        ),
        ("ident", r"\$?[A-Za-z_][A-Za-z0-9_$]*"),
    ],
    "r" => [
        ("comment", r"#[^\n]*"),
        ("string", r"\"(?:\\.|[^\"\\])*\""),
        ("string", r"'(?:\\.|[^'\\])*'"),
        ("string", r"`[^`]*`"),
        ("number", r"\b(?:0x[0-9a-fA-F]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?L?)\b"),
        ("ident", r"[A-Za-z.][A-Za-z0-9._]*"),
    ],
    "csharp" => [
        ("comment", r"//[^\n]*"),
        ("comment", r"/\*[\s\S]*?\*/"),
        ("string", r"\$?@?\"(?:\"\"|\\.|[^\"\\])*\""),
        ("string", r"'(?:\\.|[^'\\])'"),
        ("number", r"\b(?:0x[0-9a-fA-F_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?[fFdDmM]?)\b"),
        ("ident", r"@?[A-Za-z_][A-Za-z0-9_]*"),
    ],
    "java" => [
        ("comment", r"//[^\n]*"),
        ("comment", r"/\*[\s\S]*?\*/"),
        ("string", r"\"\"\"[\s\S]*?\"\"\""),
        ("string", r"\"(?:\\.|[^\"\\])*\""),
        ("string", r"'(?:\\.|[^'\\])'"),
        ("number", r"\b(?:0x[0-9a-fA-F_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?[fFdDlL]?)\b"),
        ("ident", r"[A-Za-z_][A-Za-z0-9_]*"),
    ],
    "swift" => [
        ("comment", r"//[^\n]*"),
        ("comment", r"/\*[\s\S]*?\*/"),
        ("string", r"\"\"\"[\s\S]*?\"\"\""),
        ("string", r"\"(?:\\.|[^\"\\])*\""),
        ("number", r"\b(?:0x[0-9a-fA-F_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)\b"),
        ("ident", r"[A-Za-z_][A-Za-z0-9_]*"),
    ],
    "fortran" => [
        ("comment", r"![^\n]*"),
        ("string", r"'(?:''|[^'\n])*'"),
        ("string", r"\"(?:\"\"|[^\"\n])*\""),
        ("number", r"\b\d[\d_]*(?:\.\d+)?(?:_[A-Za-z0-9_]+)?(?:[eEdD][+-]?\d+)?\b"),
        ("ident", r"[A-Za-z_][A-Za-z0-9_]*"),
    ],
    "fsharp" => [
        ("comment", r"//[^\n]*"),
        ("comment", r"\(\*[\s\S]*?\*\)"),
        ("string", r"\"\"\"[\s\S]*?\"\"\""),
        ("string", r"\"(?:\\.|[^\"\\])*\""),
        ("string", r"'(?:\\.|[^'\\])'"),
        ("number", r"\b(?:0x[0-9a-fA-F_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?[yUL]?)\b"),
        ("ident", r"[A-Za-z_][A-Za-z0-9_']*"),
    ],
    "sh" => [
        ("comment", r"(?<![^\s])#[^\n]*"),
        ("string", r"\"(?:\\.|[^\"\\])*\""),
        ("string", r"'[^']*'"),
        ("variable", r"\$(?:\{[^}]*\}|[A-Za-z_][A-Za-z0-9_]*)"),
        ("flag", r"(?<![^\s])--?[A-Za-z][A-Za-z0-9_-]*"),
        ("ident", r"[A-Za-z_][A-Za-z0-9_.-]*"),
    ],
    "toml" => [
        ("comment", r"#[^\n]*"),
        ("string", r"\"(?:\\.|[^\"\\])*\""),
        ("type", r"^\s*\[[^\]\n]*\]"m),
        ("keyword", r"\b(?:true|false)\b"),
        ("number", r"\b\d[\d_.]*\b"),
        ("fn", r"^\s*[A-Za-z0-9_.-]+(?=\s*=)"m),
    ],
)
for alias in ("bash", "shell", "console")
    _RULES[alias] = _RULES["sh"]
end
for alias in ("py", "python3")
    _RULES[alias] = _RULES["python"]
end
for alias in ("ts", "javascript", "js", "mjs", "cjs", "jsx", "tsx")
    _RULES[alias] = _RULES["typescript"]
end
_RULES["golang"] = _RULES["go"]
_RULES["rs"] = _RULES["rust"]
_RULES["c++"] = _RULES["cpp"]
_RULES["cs"] = _RULES["csharp"]
_RULES["f90"] = _RULES["fortran"]
_RULES["fs"] = _RULES["fsharp"]
_RULES["mojo"] = _RULES["python"]

function _escape(s::AbstractString)
    return replace(s, "&" => "&amp;", "<" => "&lt;", ">" => "&gt;", "\"" => "&quot;")
end

function _unescape(s::AbstractString)
    s = replace(s, r"&#(\d+);" => m -> string(Char(parse(Int, m[3:(end - 1)]))))
    s = replace(
        s, r"&#x([0-9a-fA-F]+);" => m -> string(Char(parse(Int, m[4:(end - 1)]; base=16)))
    )
    return replace(
        s, "&lt;" => "<", "&gt;" => ">", "&quot;" => "\"", "&apos;" => "'", "&amp;" => "&"
    )
end

# Type-like names: capitalized and containing a lowercase letter (`Float64`,
# `Workspace`), so single-letter matrices such as `A` or `B` stay plain.
_typelike(word) = isuppercase(first(word)) && any(islowercase, word)

# Classifies an identifier token for `lang`, given the source text after it.
function _ident_class(lang, word, rest)
    if lang == "julia"
        word in _JULIA_KEYWORDS && return "keyword"
        _typelike(word) && return "type"
        startswith(rest, "(") && return "fn"
    elseif lang == "zig"
        word in _ZIG_KEYWORDS && return "keyword"
        (word in _ZIG_TYPES || _typelike(word)) && return "type"
        startswith(rest, "(") && return "fn"
    elseif lang == "go"
        word in _GO_KEYWORDS && return "keyword"
        _typelike(word) && return "type"
        startswith(rest, "(") && return "fn"
    elseif lang in ("rust", "rs")
        word in _RUST_KEYWORDS && return "keyword"
        _typelike(word) && return "type"
        startswith(rest, "(") && return "fn"
    elseif lang in ("cpp", "c++")
        word in _CPP_KEYWORDS && return "keyword"
        _typelike(word) && return "type"
        startswith(rest, "(") && return "fn"
    elseif lang in ("python", "py", "python3")
        word in _PYTHON_KEYWORDS && return "keyword"
        word in _PYTHON_BUILTINS && return "builtin"
        _typelike(word) && return "type"
        startswith(rest, "(") && return "fn"
    elseif lang in ("typescript", "ts", "javascript", "js", "mjs", "cjs", "jsx", "tsx")
        word in _TS_KEYWORDS && return "keyword"
        word in _TS_BUILTINS && return "builtin"
        _typelike(word) && return "type"
        startswith(rest, "(") && return "fn"
    elseif lang == "r"
        word in _R_KEYWORDS && return "keyword"
        _typelike(word) && return "type"
        startswith(rest, "(") && return "fn"
    elseif lang in ("csharp", "cs")
        word in _CSHARP_KEYWORDS && return "keyword"
        _typelike(word) && return "type"
        startswith(rest, "(") && return "fn"
    elseif lang == "java"
        word in _JAVA_KEYWORDS && return "keyword"
        _typelike(word) && return "type"
        startswith(rest, "(") && return "fn"
    elseif lang == "swift"
        word in _SWIFT_KEYWORDS && return "keyword"
        _typelike(word) && return "type"
        startswith(rest, "(") && return "fn"
    elseif lang in ("fortran", "f90")
        word in _FORTRAN_KEYWORDS && return "keyword"
        startswith(rest, "(") && return "fn"
    elseif lang in ("fsharp", "fs")
        word in _FSHARP_KEYWORDS && return "keyword"
        _typelike(word) && return "type"
        startswith(rest, "(") && return "fn"
    elseif lang == "mojo"
        word in _PYTHON_KEYWORDS && return "keyword"
        _typelike(word) && return "type"
        startswith(rest, "(") && return "fn"
    elseif lang in ("sh", "bash", "shell", "console")
        word in _SH_KEYWORDS && return "keyword"
    end
    return nothing
end

"""
    highlight(code, lang) -> String

Returns `code` HTML-escaped, with tokens wrapped in `<span class="hl-…">`.
Unsupported languages are only escaped.
"""
function highlight(code::AbstractString, lang::AbstractString)
    rules = get(_RULES, lang, nothing)
    rules === nothing && return _escape(code)
    out = IOBuffer()
    plain = IOBuffer() # pending unhighlighted text
    flush_plain() = (print(out, _escape(String(take!(plain)))); nothing)
    i = firstindex(code)
    n = ncodeunits(code)
    while i <= n
        matched = false
        for (cls, re) in rules
            m = match(re, code, i)
            (m === nothing || m.offset != i) && continue
            tok = m.match
            isempty(tok) && continue
            if cls == "ident"
                cls = _ident_class(lang, tok, SubString(code, i + ncodeunits(tok)))
            end
            if cls === nothing
                print(plain, tok)
            else
                flush_plain()
                print(out, "<span class=\"hl-", cls, "\">", _escape(tok), "</span>")
            end
            i += ncodeunits(tok)
            matched = true
            break
        end
        if !matched
            print(plain, code[i])
            i = nextind(code, i)
        end
    end
    flush_plain()
    return String(take!(out))
end

"""
    highlight_code_blocks(html) -> String

Highlights every fenced code block in stdlib-Markdown HTML output.
"""
function highlight_code_blocks(html::AbstractString)
    return replace(
        html,
        r"<pre><code class=\"language-([A-Za-z0-9_+-]+)\">([\s\S]*?)</code></pre>" =>
            function (m)
                mm = match(
                    r"<pre><code class=\"language-([A-Za-z0-9_+-]+)\">([\s\S]*?)</code></pre>",
                    m,
                )
                lang = lowercase(mm[1])
                body = highlight(_unescape(mm[2]), lang)
                return "<pre><code class=\"language-$(lang)\">$(body)</code></pre>"
            end,
    )
end

const HIGHLIGHT_CSS = """
.hl-comment { color:var(--hl-comment); font-style:italic; }
.hl-string { color:var(--hl-string); }
.hl-keyword { color:var(--hl-keyword); font-weight:600; }
.hl-type { color:var(--hl-type); }
.hl-fn { color:var(--hl-fn); }
.hl-number { color:var(--hl-number); }
.hl-macro, .hl-builtin { color:var(--hl-macro); }
.hl-variable, .hl-flag { color:var(--hl-variable); }
"""
