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
# `compile_zig = true` builds `native/zig-out/lib/libjabr.*` automatically from
# `native/` with `zig build lib -Dtypes=<zig_types>` at precompile/module-load
# time. `zig_types` selects the scalar types exported by the native library;
# the ABI tags are `f16`, `f32`, `f64`, `f80`, `f128` and their complex
# counterparts `c16`, `c32`, `c64`, `c80`, `c128` (or `"all"`).

using Preferences

const _ZIG_TYPE_TAGS = (
    "f16", "f32", "f64", "f80", "f128", "c16", "c32", "c64", "c80", "c128"
)

function _normalize_zig_types(raw)
    names = if raw isa AbstractString
        split(raw, ',')
    elseif raw isa AbstractVector || raw isa Tuple
        raw
    else
        throw(
            ArgumentError(
                "Jabr preference `zig_types` must be a vector of type tags or a comma-separated string; got $(repr(raw))",
            ),
        )
    end
    out = String[]
    for x in names
        s = lowercase(strip(string(x)))
        isempty(s) && continue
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
    isempty(out) && throw(
        ArgumentError(
            "Jabr preference `zig_types` must list at least one scalar type ($(join(_ZIG_TYPE_TAGS, ", ")) or \"all\")",
        ),
    )
    return out
end

const _PREF_COMPILE_ZIG = let
    v = @load_preference("compile_zig", false)
    v isa Bool || throw(
        ArgumentError("Jabr preference `compile_zig` must be a Bool; got $(repr(v))"),
    )
    v
end
const _PREF_ZIG_TYPES = _normalize_zig_types(@load_preference("zig_types", ["f32", "f64"]))
