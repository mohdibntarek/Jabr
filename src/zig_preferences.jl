# Preferences controlling the optional Zig backend (`Jabr.Zig`).
#
# Preferences are read at precompile time, so they must be written before
# `Jabr` is loaded/precompiled (changing them later invalidates the precompile
# cache and reloads `Jabr` with the new configuration):
#
#     [Jabr]
#     compile_zig = true
#     zig_types = ["f32", "f64"]
#
# `compile_zig = true` builds libjabr automatically from `native/` with
# `zig build lib -Dtypes=<zig_types>` at precompile/module-load time, into a
# directory per type set (`native/zig-out/prefs/<types>/lib/`), so projects
# with different `zig_types` sharing one Jabr checkout do not rebuild each
# other's library. `zig_types` selects the scalar types exported by the native
# library; the ABI tags are `f16`, `f32`, `f64`, `f80`, `f128` and their
# complex counterparts `c16`, `c32`, `c64`, `c80`, `c128` (or `"all"`).

using Preferences

const _ZIG_TYPE_TAGS = (
    "f16", "f32", "f64", "f80", "f128", "c16", "c32", "c64", "c80", "c128"
)

# Separators of the native `-Dtypes` parser (`native/src/types_spec.zig`):
# commas and ASCII whitespace.
const _ZIG_TYPE_SEPARATORS = (',', ' ', '\t', '\r', '\n', '\v', '\f')

# `empty_all=true` follows the native parser for the `libjabr.types` record a
# build writes verbatim, where an empty spec means every type; a preference
# that lists no type is an error instead.
function _normalize_zig_types(raw; empty_all::Bool=false)
    names = if raw isa AbstractString
        split(raw, _ZIG_TYPE_SEPARATORS; keepempty=false)
    elseif raw isa AbstractVector || raw isa Tuple
        raw
    else
        throw(
            ArgumentError(
                "Jabr preference `zig_types` must be a vector of type tags or a string of tags separated by commas or whitespace; got $(repr(raw))",
            ),
        )
    end
    out = String[]
    for x in names
        s = lowercase(strip(in(_ZIG_TYPE_SEPARATORS), string(x)))
        isempty(s) && continue
        any(in(_ZIG_TYPE_SEPARATORS), s) && throw(
            ArgumentError(
                "Jabr preference `zig_types`: $(repr(s)) is not a single type tag; list each tag as its own vector element",
            ),
        )
        if s == "all" || s == "*"
            for t in _ZIG_TYPE_TAGS
                t in out || push!(out, t)
            end
            continue
        end
        s in _ZIG_TYPE_TAGS || throw(
            ArgumentError(
                "Jabr preference `zig_types`: unknown scalar type $(repr(s)); valid tags are $(join(_ZIG_TYPE_TAGS, ", ")) (or \"all\")",
            ),
        )
        s in out || push!(out, s)
    end
    isempty(out) && empty_all && return collect(String, _ZIG_TYPE_TAGS)
    isempty(out) && throw(
        ArgumentError(
            "Jabr preference `zig_types` must list at least one scalar type ($(join(_ZIG_TYPE_TAGS, ", ")) or \"all\")",
        ),
    )
    # Canonical order, so the same set of types always names the same build.
    return String[t for t in _ZIG_TYPE_TAGS if t in out]
end

# Invalid preferences never stop Jabr from loading: they are collected here,
# reported when Jabr loads (see `Zig._init!`), and only disable the automatic
# build (an invalid `compile_zig` counts as `false`; an invalid `zig_types`
# makes a `compile_zig` build fail with this message).
const _PREF_ERRORS = String[]

const _PREF_COMPILE_ZIG = let
    v = @load_preference("compile_zig", false)
    v isa Bool || push!(
        _PREF_ERRORS,
        "Jabr preference `compile_zig` must be a Bool; got $(repr(v)) (treated as false)",
    )
    v === true
end
const _PREF_ZIG_TYPES = try
    _normalize_zig_types(@load_preference("zig_types", ["f32", "f64"]))
catch e
    e isa ArgumentError || rethrow()
    push!(_PREF_ERRORS, e.msg)
    String[]
end
