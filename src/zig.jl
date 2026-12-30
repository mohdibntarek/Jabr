# `Jabr.Zig`: layout matrices that call the native Zig kernels through the C
# ABI of `libjabr` (see `native/include/jabr.h`).

"""
    Jabr.Zig

Layout matrices backed by the native Zig kernels: [`Zig.LayoutMatrix`](@ref),
with the aliases `Zig.RowMajorMatrix`/`Zig.ColMajorMatrix` (exported from
`Jabr` as `ZigRowMajorMatrix`/`ZigColMajorMatrix`). They store data exactly
like the Julia family (a `Memory` plus offset, rows, cols, leading dimension)
and only differ in the kernels they dispatch to, so conversions between the
families and to/from `Matrix` are zero-copy.

Supported element types are those of the C ABI: `Float16`, `Float32`,
`Float64`, [`Float80`](@ref), [`Float128`](@ref) and `Complex` of each.
A particular `libjabr` build may include only a subset of them (chosen by the
`zig_types` preference, default `f32` and `f64`); see
[`Zig.compiled_types`](@ref) and [`Zig.isavailable`](@ref). `Float80`/`Float128`
mirror Zig's `f80`/`f128` bit for bit; their arithmetic is performed by the Zig
library, so results match Zig exactly.

The library is `native/zig-out/lib/libjabr.$(Base.Libc.Libdl.dlext)` (build it
with `zig build lib` in `native/`), or the path in `ENV["JABR_LIB"]`. Setting
the Jabr preference `compile_zig = true` builds it automatically at
precompile/module-load time with the scalar types in `zig_types`.
[`Zig.isavailable()`](@ref) reports whether it can be loaded.

If no library (or no build of a requested element type) is available, Zig
operations throw an error explaining how to build it; the pure-Julia backend is
unaffected.
"""
module Zig

using ..Jabr: Jabr, AbstractLayoutMatrix, MemoryLayout, RowMajor, ColMajor

const _Libdl = Base.Libc.Libdl

# ---------------------------------------------------------------------------
# Library loading
# ---------------------------------------------------------------------------

const _handle = Ref{Ptr{Cvoid}}(C_NULL)
const _type_mask = Ref{UInt32}(0)
const _SYM_REFS = Ref{Ptr{Cvoid}}[]
const _load_lock = ReentrantLock()
const _NATIVE_DIR = normpath(joinpath(@__DIR__, "..", "native"))
const _BUILD_MARKER = joinpath(_NATIVE_DIR, "zig-out", "lib", ".jabr-types")

function _default_libpath()
    return normpath(joinpath(_NATIVE_DIR, "zig-out", "lib", "libjabr." * _Libdl.dlext))
end

"""
    Zig.libpath() -> String

Path of the `libjabr` shared library that `Jabr.Zig` loads:
`ENV["JABR_LIB"]` if set, otherwise `native/zig-out/lib/libjabr.<ext>` in the
Jabr source tree.
"""
function libpath()
    p = get(ENV, "JABR_LIB", "")
    isempty(p) || return p
    return _default_libpath()
end

# ---------------------------------------------------------------------------
# Optional automatic compilation (`compile_zig` / `zig_types` preferences)
# ---------------------------------------------------------------------------

function _build_sources()
    paths = String[
        joinpath(_NATIVE_DIR, "build.zig"), joinpath(_NATIVE_DIR, "include", "jabr.h")
    ]
    srcdir = joinpath(_NATIVE_DIR, "src")
    if isdir(srcdir)
        for (root, _, files) in walkdir(srcdir)
            for f in files
                endswith(f, ".zig") && push!(paths, joinpath(root, f))
            end
        end
    end
    return paths
end

function _lib_is_fresh(types::Vector{String})
    lib = _default_libpath()
    isfile(lib) || return false
    isfile(_BUILD_MARKER) || return false
    try
        read(_BUILD_MARKER, String) == join(types, ",") || return false
    catch
        return false
    end
    latest = 0.0
    for p in _build_sources()
        isfile(p) && (latest = max(latest, mtime(p)))
    end
    return mtime(lib) >= latest
end

function _compile_zig_lib!(types::Vector{String})
    zig = get(ENV, "JABR_ZIG", "zig")
    spec = join(types, ",")
    @info "Jabr.Zig: compiling libjabr ($spec)"
    outbuf = IOBuffer()
    errbuf = IOBuffer()
    proc = try
        cmd = Cmd(Cmd(String[zig, "build", "lib", "-Dtypes=" * spec]); dir=_NATIVE_DIR)
        run(pipeline(ignorestatus(cmd); stdout=outbuf, stderr=errbuf))
    catch e
        throw(
            ErrorException(
                "Jabr.Zig: could not run `$zig build lib -Dtypes=$spec` in $_NATIVE_DIR. " *
                "Install Zig 0.17+ and make sure `zig` is on PATH (or set ENV[\"JABR_ZIG\"]), " *
                "or disable automatic compilation with the Jabr preference `compile_zig = false` " *
                "(manual builds and ENV[\"JABR_LIB\"] still work). Underlying error: " *
                sprint(showerror, e),
            ),
        )
    end
    if proc.exitcode != 0
        out = String(take!(outbuf))
        err = String(take!(errbuf))
        detail = strip(isempty(err) ? out : err)
        throw(
            ErrorException(
                "Jabr.Zig: `zig build lib -Dtypes=$spec` failed with exit code $(proc.exitcode)." *
                (isempty(detail) ? "" : "\n" * detail),
            ),
        )
    end
    isfile(_default_libpath()) || throw(
        ErrorException(
            "Jabr.Zig: `zig build lib -Dtypes=$spec` succeeded but did not produce $(_default_libpath())",
        ),
    )
    mkpath(dirname(_BUILD_MARKER))
    write(_BUILD_MARKER, spec)
    return nothing
end

function _ensure_zig_lib!()
    # An explicit JABR_LIB path takes precedence over automatic compilation.
    isempty(get(ENV, "JABR_LIB", "")) || return nothing
    types = Jabr._PREF_ZIG_TYPES
    _lib_is_fresh(types) && return nothing
    _compile_zig_lib!(types)
    return nothing
end

function _load()
    h = _handle[]
    h != C_NULL && return h
    lock(_load_lock) do
        if _handle[] == C_NULL
            p = libpath()
            h2 = _Libdl.dlopen(p, _Libdl.RTLD_NOW; throw_error=false)
            if h2 === nothing
                throw(
                    ErrorException(
                        "Jabr.Zig: cannot load $p. Build it with `zig build lib` in Jabr's native/ " *
                        "directory (Zig 0.17), point ENV[\"JABR_LIB\"] at an existing library, or " *
                        "enable automatic compilation with the Jabr preferences " *
                        "`compile_zig = true` and `zig_types = [\"f32\", \"f64\"]`.",
                    ),
                )
            end
            v = ccall(_Libdl.dlsym(h2, :jabr_version), Cint, ())
            v == 3 || throw(
                ErrorException(
                    "Jabr.Zig: $p has ABI version $v; expected 3 (rebuild with `zig build lib`)",
                ),
            )
            has = _Libdl.dlsym(h2, :jabr_has_type; throw_error=false)
            has === nothing && throw(
                ErrorException(
                    "Jabr.Zig: $p does not export jabr_has_type (rebuild with `zig build lib`)",
                ),
            )
            hastype = has::Ptr{Cvoid}
            mask = UInt32(0)
            for (i, (_, tag)) in enumerate(_TYPES)
                ccall(hastype, Cint, (Cstring,), tag) != 0 && (mask |= UInt32(1) << (i - 1))
            end
            _type_mask[] = mask
            _handle[] = h2
        end
    end
    return _handle[]
end

"""
    Zig.isavailable() -> Bool

Whether the `libjabr` shared library can be loaded.

    Zig.isavailable(T::Type) -> Bool

Whether the library is loadable and was compiled with kernels for element
type `T` (for example `Zig.isavailable(ComplexF64)`).
"""
function isavailable()
    try
        _load()
        return true
    catch
        return false
    end
end

@inline function _sym(r::Base.RefValue{Ptr{Cvoid}}, name::Symbol)
    p = r[]
    p != C_NULL && return p
    return _sym_slow(r, name)
end
@noinline function _sym_slow(r, name)
    h = _load()
    p = _Libdl.dlsym(h, name; throw_error=false)
    p === nothing && _missing_symbol(name)
    r[] = p
    return p
end

@noinline function _missing_symbol(name)
    s = String(name)
    msg = "Jabr.Zig: symbol $s is missing from $(libpath())."
    if startswith(s, "jabr_")
        parts = split(s, '_'; limit=3)
        if length(parts) == 3
            tag = parts[2]
            for (T, t) in _TYPES
                if t == tag
                    msg *=
                        " Element type $T ($tag) is not compiled into this libjabr; " *
                        "add \"$tag\" to Jabr's `zig_types` preference (or rebuild with " *
                        "`zig build lib -Dtypes=...`)."
                    break
                end
            end
        end
    end
    throw(ErrorException(msg))
end

# ---------------------------------------------------------------------------
# Float80 / Float128: bit-compatible mirrors of Zig's f80 / f128
# ---------------------------------------------------------------------------

"""
    Float80 <: AbstractFloat

x87 80-bit extended precision (64-bit significand), stored in 16 bytes like
Zig's `f80` (the upper 6 bytes are zero). Arithmetic, comparisons, rounding,
parsing and printing call the Zig library, so they are exactly Zig's.
Convert with `Float80(x)` from `Float64`, integers, `BigFloat` or strings.
"""
primitive type Float80 <: AbstractFloat 128 end

"""
    Float128 <: AbstractFloat

IEEE 754 binary128 (113-bit significand), bit-compatible with Zig's `f128`.
Arithmetic is performed by the Zig library (software quad precision).
"""
primitive type Float128 <: AbstractFloat 128 end

const _ExtFloat = Union{Float80,Float128}

const _MASK80 = (UInt128(1) << 80) - 1
_canon(x::Float80) = reinterpret(Float80, reinterpret(UInt128, x) & _MASK80)
_canon(x::Float128) = x
_signmask(::Type{Float80}) = UInt128(1) << 79
_signmask(::Type{Float128}) = UInt128(1) << 127
_tname(::Type{Float80}) = "f80"
_tname(::Type{Float128}) = "f128"

for (F, t) in ((Float80, "f80"), (Float128, "f128"))
    for f in (
        :from_f64,
        :to_f64,
        :from_i64,
        :to_i64,
        :add,
        :sub,
        :mul,
        :div,
        :rem,
        :fma,
        :sqrt,
        :trunc,
        :floor,
        :ceil,
        :round,
        :cmp,
        :parse,
        :format,
    )
        ref = Symbol(:_p_, t, :_, f)
        name = QuoteNode(Symbol("jabr_", t, "_", f))
        @eval const $ref = Ref{Ptr{Cvoid}}(C_NULL)
        push!(_SYM_REFS, getfield(@__MODULE__, ref))
        @eval @inline _fp(::Type{$F}, ::Val{$(QuoteNode(f))}) = _sym($ref, $name)
    end
end

@inline function _binop(::Type{F}, op::Val, a::F, b::F) where {F<:_ExtFloat}
    out = Ref{F}()
    ccall(_fp(F, op), Cvoid, (Ref{F}, Ref{F}, Ref{F}), a, b, out)
    return _canon(out[])
end
@inline function _unop(::Type{F}, op::Val, a::F) where {F<:_ExtFloat}
    out = Ref{F}()
    ccall(_fp(F, op), Cvoid, (Ref{F}, Ref{F}), a, out)
    return _canon(out[])
end

function (::Type{F})(x::Float64) where {F<:_ExtFloat}
    out = Ref{F}()
    ccall(_fp(F, Val(:from_f64)), Cvoid, (Float64, Ref{F}), x, out)
    return _canon(out[])
end
(::Type{F})(x::Union{Float16,Float32}) where {F<:_ExtFloat} = F(Float64(x))
(::Type{F})(x::Bool) where {F<:_ExtFloat} = F(Float64(x))
function (::Type{F})(x::Int64) where {F<:_ExtFloat}
    out = Ref{F}()
    ccall(_fp(F, Val(:from_i64)), Cvoid, (Int64, Ref{F}), x, out)
    return _canon(out[])
end
function (::Type{F})(x::Union{Int8,Int16,Int32,UInt8,UInt16,UInt32}) where {F<:_ExtFloat}
    return F(Int64(x))
end
function (::Type{F})(x::Integer) where {F<:_ExtFloat}
    return typemin(Int64) <= x <= typemax(Int64) ? F(Int64(x)) : parse(F, string(x))
end
function (::Type{F})(x::BigFloat) where {F<:_ExtFloat}
    return isfinite(x) ? parse(F, string(x)) : F(Float64(x))
end
(::Type{F})(x::Rational) where {F<:_ExtFloat} = F(numerator(x)) / F(denominator(x))
(::Type{F})(x::F) where {F<:_ExtFloat} = x
Float80(x::Float128) = parse(Float80, string(x))
Float128(x::Float80) = parse(Float128, string(x))
(::Type{F})(x::AbstractString) where {F<:_ExtFloat} = parse(F, x)

Base.Float64(x::F) where {F<:_ExtFloat} = ccall(_fp(F, Val(:to_f64)), Float64, (Ref{F},), x)
Base.Float32(x::_ExtFloat) = Float32(Float64(x))
Base.Float16(x::_ExtFloat) = Float16(Float64(x))
Base.BigFloat(x::_ExtFloat; kws...) = BigFloat(string(x); kws...)
function Base.Int64(x::F) where {F<:_ExtFloat}
    (
        isfinite(x) &&
        trunc(x) == x &&
        F(-9.223372036854775808e18) <= x < F(9.223372036854775808e18)
    ) || throw(InexactError(:Int64, Int64, x))
    return ccall(_fp(F, Val(:to_i64)), Int64, (Ref{F},), x)
end
(::Type{I})(x::_ExtFloat) where {I<:Integer} = I(Int64(x))
Base.Bool(x::_ExtFloat) =
    if iszero(x)
        false
    elseif x == one(x)
        true
    else
        throw(InexactError(:Bool, Bool, x))
    end

function Base.parse(::Type{F}, s::AbstractString) where {F<:_ExtFloat}
    str = String(strip(s))
    out = Ref{F}()
    st = ccall(
        _fp(F, Val(:parse)), Cint, (Ptr{UInt8}, Csize_t, Ref{F}), str, sizeof(str), out
    )
    st == 0 || throw(ArgumentError("cannot parse $(repr(s)) as $F"))
    return _canon(out[])
end
function Base.tryparse(::Type{F}, s::AbstractString) where {F<:_ExtFloat}
    try
        return parse(F, s)
    catch
        return nothing
    end
end

function Base.string(x::F) where {F<:_ExtFloat}
    buf = Vector{UInt8}(undef, 64)
    n = ccall(
        _fp(F, Val(:format)), Csize_t, (Ref{F}, Ptr{UInt8}, Csize_t), x, buf, length(buf)
    )
    return String(resize!(buf, n))
end
Base.show(io::IO, x::F) where {F<:_ExtFloat} = print(io, F, "(\"", string(x), "\")")
Base.print(io::IO, x::_ExtFloat) = print(io, string(x))

Base.:+(a::F, b::F) where {F<:_ExtFloat} = _binop(F, Val(:add), a, b)
Base.:-(a::F, b::F) where {F<:_ExtFloat} = _binop(F, Val(:sub), a, b)
Base.:*(a::F, b::F) where {F<:_ExtFloat} = _binop(F, Val(:mul), a, b)
Base.:/(a::F, b::F) where {F<:_ExtFloat} = _binop(F, Val(:div), a, b)
Base.rem(a::F, b::F) where {F<:_ExtFloat} = _binop(F, Val(:rem), a, b)
Base.:-(a::F) where {F<:_ExtFloat} = reinterpret(F, reinterpret(UInt128, a) ⊻ _signmask(F))
function Base.abs(a::F) where {F<:_ExtFloat}
    return reinterpret(F, reinterpret(UInt128, a) & ~_signmask(F))
end
Base.signbit(a::F) where {F<:_ExtFloat} = reinterpret(UInt128, a) & _signmask(F) != 0
Base.sqrt(a::F) where {F<:_ExtFloat} = _unop(F, Val(:sqrt), a)
Base.trunc(a::F) where {F<:_ExtFloat} = _unop(F, Val(:trunc), a)
Base.floor(a::F) where {F<:_ExtFloat} = _unop(F, Val(:floor), a)
Base.ceil(a::F) where {F<:_ExtFloat} = _unop(F, Val(:ceil), a)
Base.round(a::F) where {F<:_ExtFloat} = _unop(F, Val(:round), a)
function Base.fma(a::F, b::F, c::F) where {F<:_ExtFloat}
    out = Ref{F}()
    ccall(_fp(F, Val(:fma)), Cvoid, (Ref{F}, Ref{F}, Ref{F}, Ref{F}), a, b, c, out)
    return _canon(out[])
end
Base.muladd(a::F, b::F, c::F) where {F<:_ExtFloat} = a * b + c
function Base.hypot(a::F, b::F) where {F<:_ExtFloat}
    x, y = abs(a), abs(b)
    m = x < y ? y : x
    (iszero(m) || isinf(m)) && return m
    return m * sqrt((x / m) * (x / m) + (y / m) * (y / m))
end
Base.abs(z::Complex{F}) where {F<:_ExtFloat} = hypot(real(z), imag(z))

@inline _cmp(a::F, b::F) where {F<:_ExtFloat} =
    ccall(_fp(F, Val(:cmp)), Cint, (Ref{F}, Ref{F}), a, b)
@inline _cmp(a::Float80, b::Float128) = _cmp(Float128(a), b)
@inline _cmp(a::Float128, b::Float80) = _cmp(a, Float128(b))
Base.:(==)(a::F, b::F) where {F<:_ExtFloat} = _cmp(a, b) == 0
Base.:<(a::F, b::F) where {F<:_ExtFloat} = _cmp(a, b) == -1
Base.:<=(a::F, b::F) where {F<:_ExtFloat} = (c=_cmp(a, b); c == -1 || c == 0)
function Base.isless(a::F, b::F) where {F<:_ExtFloat}
    if isnan(a)
        false
    elseif isnan(b)
        true
    else
        (signbit(a) && !signbit(b) && iszero(a) && iszero(b)) || a < b
    end
end
Base.isnan(a::_ExtFloat) = _cmp(a, a) == 2
Base.isinf(a::F) where {F<:_ExtFloat} = !isnan(a) && isnan(a - a)
Base.isfinite(a::F) where {F<:_ExtFloat} = !isnan(a - a)
Base.iszero(a::F) where {F<:_ExtFloat} = reinterpret(UInt128, abs(a)) == 0
function Base.hash(x::_ExtFloat, h::UInt)
    return if isfinite(x) && Float64(x) == x
        hash(Float64(x), h)
    else
        hash(reinterpret(UInt128, _canon(x)), h)
    end
end

Base.zero(::Type{F}) where {F<:_ExtFloat} = reinterpret(F, UInt128(0))
Base.one(::Type{F}) where {F<:_ExtFloat} = F(1.0)
Base.precision(::Type{Float80}) = 64
Base.precision(::Type{Float128}) = 113
Base.eps(::Type{F}) where {F<:_ExtFloat} = F(2.0^(1 - precision(F)))
Base.floatmax(::Type{Float80}) = parse(Float80, "1.18973149535723176502e4932")
function Base.floatmax(::Type{Float128})
    return parse(Float128, "1.18973149535723176508575932662800702e4932")
end
Base.floatmin(::Type{Float80}) = parse(Float80, "3.36210314311209350626e-4932")
function Base.floatmin(::Type{Float128})
    return parse(Float128, "3.36210314311209350626267781732175260e-4932")
end
Base.typemax(::Type{F}) where {F<:_ExtFloat} = F(Inf)
Base.typemin(::Type{F}) where {F<:_ExtFloat} = F(-Inf)
Base.float(::Type{F}) where {F<:_ExtFloat} = F
Base.widen(::Type{Float80}) = Float128

function Base.promote_rule(
    ::Type{F}, ::Type{<:Union{Float16,Float32,Float64,Integer}}
) where {F<:_ExtFloat}
    return F
end
Base.promote_rule(::Type{F}, ::Type{<:Rational}) where {F<:_ExtFloat} = F
Base.promote_rule(::Type{Float128}, ::Type{Float80}) = Float128
Base.promote_rule(::Type{BigFloat}, ::Type{<:_ExtFloat}) = BigFloat
Base.convert(::Type{F}, x::Real) where {F<:_ExtFloat} = F(x)
Base.convert(::Type{F}, x::F) where {F<:_ExtFloat} = x

# ---------------------------------------------------------------------------
# Supported element types and the matrix family
# ---------------------------------------------------------------------------

const _TYPES = (
    (Float16, "f16"),
    (Float32, "f32"),
    (Float64, "f64"),
    (Float80, "f80"),
    (Float128, "f128"),
    (ComplexF16, "c16"),
    (ComplexF32, "c32"),
    (ComplexF64, "c64"),
    (Complex{Float80}, "c80"),
    (Complex{Float128}, "c128"),
)

"""
    Zig.ScalarTypes

Union of the element types supported by the Zig kernels: `Float16`,
`Float32`, `Float64`, `Float80`, `Float128` and `Complex` of each.
"""
const ScalarTypes = Union{map(first, _TYPES)...}

_abi_supported(::Type{T}) where {T} = T <: ScalarTypes && isconcretetype(T)
_supported(::Type{T}) where {T} = _abi_supported(T) && _available(T)

for (i, (T, t)) in enumerate(_TYPES)
    bit = UInt32(1) << (i - 1)
    @eval @inline _type_bit(::Type{$T}) = $bit
    @eval @inline _type_tag(::Type{$T}) = $t
end
@inline _type_bit(::Type) = UInt32(0)
@inline _type_tag(::Type{T}) where {T} = string(T)

@inline function _compiled(::Type{T}) where {T}
    bit = _type_bit(T)
    return bit != 0 && (_type_mask[] & bit) != 0
end

@inline function _available(::Type{T}) where {T}
    bit = _type_bit(T)
    bit == 0 && return false
    if _handle[] == C_NULL
        isavailable() || return false
    end
    return (_type_mask[] & bit) != 0
end

function isavailable(::Type{T}) where {T}
    return _available(T)
end

"""
    Zig.configure(; compile_zig=nothing, types=nothing) -> nothing

Write Jabr's `compile_zig` and/or `zig_types` preferences to the active
project's `LocalPreferences.toml` using Preferences.jl. `types` accepts the
same values as the `zig_types` preference (a vector of ABI type tags such as
`["f32", "f64", "c64"]`, or `"all"`). The new settings take effect the next
time `Jabr` is precompiled or reloaded, e.g. after restarting Julia or
running `Pkg.precompile()`.
"""
function configure(; compile_zig=nothing, types=nothing)
    pairs = Pair{String,Any}[]
    if compile_zig !== nothing
        compile_zig isa Bool ||
            throw(ArgumentError("`compile_zig` must be a Bool; got $(repr(compile_zig))"))
        push!(pairs, "compile_zig" => compile_zig)
    end
    if types !== nothing
        push!(pairs, "zig_types" => Jabr._normalize_zig_types(types))
    end
    isempty(pairs) &&
        throw(ArgumentError("specify at least one of `compile_zig` or `types`"))
    Jabr.Preferences.set_preferences!(Jabr, pairs...; force=true)
    return nothing
end

"""
    Zig.compiled_types() -> Vector{String}

Scalar-type tags compiled into the loaded `libjabr` (a subset of `f16`, `f32`,
`f64`, `f80`, `f128`, `c16`, `c32`, `c64`, `c80`, `c128`), or an empty vector
when the library is unavailable.
"""
function compiled_types()
    isavailable() || return String[]
    mask = _type_mask[]
    return String[
        t for (i, (_, t)) in enumerate(_TYPES) if (mask & (UInt32(1) << (i - 1))) != 0
    ]
end

function _check_eltype(::Type{T}) where {T}
    _abi_supported(T) || throw(
        ArgumentError(
            "Zig matrices support element types $(join(map(t -> string(t[1]), _TYPES), ", ")); got $T",
        ),
    )
    _load()
    _compiled(T) || throw(
        ArgumentError(
            "Zig matrices support element type $T, but this libjabr ($(libpath())) was not " *
            "compiled with it ($(_type_tag(T))). Add \"$(_type_tag(T))\" to Jabr's `zig_types` " *
            "preference (or rebuild with `zig build lib -Dtypes=...`). Compiled types: " *
            "$(join(compiled_types(), ", ")).",
        ),
    )
    return nothing
end

"""
    Zig.LayoutMatrix{T,L} <: AbstractLayoutMatrix{T,L}

Matrix stored in `mem::Memory{T}` from element `offset + 1` with layout `L`
and leading dimension `ld`; kernel calls run the native Zig kernels. `T`
must be one of [`Zig.ScalarTypes`](@ref) (anything else throws
`ArgumentError`). Construct like the Julia family:

    Zig.RowMajorMatrix(data, rows, cols; ld=cols)   # wrap a flat buffer (no copy)
    Zig.ColMajorMatrix(A::Matrix)                   # share A's memory (no copy)
    Zig.RowMajorMatrix(transpose(A))                # also shares A's memory
    Zig.ColMajorMatrix(J::Julia.ColMajorMatrix)     # switch backend, no copy
    Zig.ColMajorMatrix{T}(undef, rows, cols)
"""
struct LayoutMatrix{T,L<:MemoryLayout} <: AbstractLayoutMatrix{T,L}
    mem::Memory{T}
    offset::Int
    rows::Int
    cols::Int
    ld::Int

    function LayoutMatrix{T,L}(
        mem::Memory{T}, offset::Int, rows::Int, cols::Int, ld::Int
    ) where {T,L<:MemoryLayout}
        _check_eltype(T)
        Jabr._layout_check(
            L,
            mem,
            offset,
            rows,
            cols,
            ld,
            L === RowMajor ? "Zig.RowMajorMatrix" : "Zig.ColMajorMatrix",
        )
        return new{T,L}(mem, offset, rows, cols, ld)
    end
end

Core.eval(@__MODULE__, Jabr._family_defs("Zig"))
Core.eval(@__MODULE__, Jabr._packed_defs("Zig"))

@doc """
    Zig.RowMajorMatrix{T} = Zig.LayoutMatrix{T,RowMajor}

Row-major matrix on the Zig kernels (exported as `ZigRowMajorMatrix`).
""" RowMajorMatrix

@doc """
    Zig.ColMajorMatrix{T} = Zig.LayoutMatrix{T,ColMajor}

Column-major matrix on the Zig kernels (exported as `ZigColMajorMatrix`).
""" ColMajorMatrix

# ---------------------------------------------------------------------------
# Workspaces and kernel calls
# ---------------------------------------------------------------------------

for (T, t) in _TYPES
    for f in (:workspace_create, :workspace_destroy, :gemm, :rankk, :symm, :trmm, :trsm)
        ref = Symbol(:_p_, t, :_, f)
        name = QuoteNode(Symbol("jabr_", t, "_", f))
        @eval const $ref = Ref{Ptr{Cvoid}}(C_NULL)
        push!(_SYM_REFS, getfield(@__MODULE__, ref))
        @eval @inline _kp(::Type{$T}, ::Val{$(QuoteNode(f))}) = _sym($ref, $name)
    end
end

"""
    Zig.Workspace{T}(max_threads=1)

Packing buffers and worker pool of the Zig kernels for element type `T`.
Threads are native (not Julia) threads; `max_threads` bounds the `threads`
argument of each call. Freed by a finalizer or explicitly with `close(ws)`.
A workspace serves one call at a time; use one per task.
"""
mutable struct Workspace{T}
    ptr::Ptr{Cvoid}
    max_threads::Int

    function Workspace{T}(max_threads::Integer=1) where {T}
        _check_eltype(T)
        max_threads >= 1 || throw(ArgumentError("max_threads must be >= 1"))
        out = Ref{Ptr{Cvoid}}(C_NULL)
        st = ccall(
            _kp(T, Val(:workspace_create)),
            Cint,
            (Csize_t, Ref{Ptr{Cvoid}}),
            max_threads,
            out,
        )
        _check_status(st, "workspace_create")
        ws = new{T}(out[], Int(max_threads))
        finalizer(_destroy!, ws)
        return ws
    end
end
Workspace(::Type{T}, max_threads::Integer=1) where {T} = Workspace{T}(max_threads)

function _destroy!(ws::Workspace{T}) where {T}
    p = ws.ptr
    if p != C_NULL
        ws.ptr = C_NULL
        ccall(_kp(T, Val(:workspace_destroy)), Cvoid, (Ptr{Cvoid},), p)
    end
    return nothing
end
Base.close(ws::Workspace) = _destroy!(ws)
Base.isopen(ws::Workspace) = ws.ptr != C_NULL

function _check_status(st::Cint, what)
    st == 0 && return nothing
    st == 1 && throw(OutOfMemoryError())
    st == 2 && throw(DimensionMismatch("Zig $what: dimension mismatch"))
    st == 3 && throw(ArgumentError("Zig $what: invalid thread count"))
    return throw(ArgumentError("Zig $what: invalid argument (status $st)"))
end

function Jabr._ws_threads(ws::Workspace, threads::Integer)
    ws.ptr == C_NULL && throw(ArgumentError("Zig workspace is closed"))
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    threads <= ws.max_threads ||
        throw(ArgumentError("workspace max_threads=$(ws.max_threads) < requested $threads"))
    return Int(threads)
end

# `jabr_matrix` descriptor.
struct _Mat
    data::Ptr{Cvoid}
    rows::Csize_t
    cols::Csize_t
    ld::Csize_t
    layout::Cint
end
@inline _desc(X::AbstractLayoutMatrix{T,L}) where {T,L} =
    _Mat(Ptr{Cvoid}(pointer(X)), X.rows, X.cols, X.ld, L === RowMajor ? Cint(0) : Cint(1))
@inline _op(tr::Bool, cj::Bool) = Cint(tr) | (Cint(cj) << 1)

function Jabr._lgemm!(
    ws::Workspace{T},
    C::AbstractLayoutMatrix{T},
    A::AbstractLayoutMatrix{T},
    atr::Bool,
    acj::Bool,
    B::AbstractLayoutMatrix{T},
    btr::Bool,
    bcj::Bool,
    a::T,
    b::T,
    nt::Int,
) where {T}
    fp = _kp(T, Val(:gemm))
    st = GC.@preserve ws C A B begin
        dc = Ref(_desc(C))
        da = Ref(_desc(A))
        db = Ref(_desc(B))
        @ccall gc_safe = true $fp(
            ws.ptr::Ptr{Cvoid},
            dc::Ref{_Mat},
            da::Ref{_Mat},
            _op(atr, acj)::Cint,
            db::Ref{_Mat},
            _op(btr, bcj)::Cint,
            Ref(a)::Ref{T},
            Ref(b)::Ref{T},
            nt::Csize_t,
        )::Cint
    end
    _check_status(st, "gemm")
    return C
end

function Jabr._lrankk!(
    ws::Workspace{T},
    C::AbstractLayoutMatrix{T},
    upper::Bool,
    herm::Bool,
    A::AbstractLayoutMatrix{T},
    ltr::Bool,
    lcj::Bool,
    B::Union{Nothing,AbstractLayoutMatrix{T}},
    rtr::Bool,
    rcj::Bool,
    a::T,
    b::T,
    nt::Int,
) where {T}
    fp = _kp(T, Val(:rankk))
    st = GC.@preserve ws C A B begin
        dc = Ref(_desc(C))
        da = Ref(_desc(A))
        if B === nothing
            @ccall gc_safe = true $fp(
                ws.ptr::Ptr{Cvoid},
                dc::Ref{_Mat},
                Cint(upper)::Cint,
                Cint(herm)::Cint,
                da::Ref{_Mat},
                _op(ltr, lcj)::Cint,
                C_NULL::Ptr{_Mat},
                Cint(0)::Cint,
                Ref(a)::Ref{T},
                Ref(b)::Ref{T},
                nt::Csize_t,
            )::Cint
        else
            db = Ref(_desc(B))
            @ccall gc_safe = true $fp(
                ws.ptr::Ptr{Cvoid},
                dc::Ref{_Mat},
                Cint(upper)::Cint,
                Cint(herm)::Cint,
                da::Ref{_Mat},
                _op(ltr, lcj)::Cint,
                db::Ref{_Mat},
                _op(rtr, rcj)::Cint,
                Ref(a)::Ref{T},
                Ref(b)::Ref{T},
                nt::Csize_t,
            )::Cint
        end
    end
    _check_status(st, herm ? "rank-k (Hermitian)" : "rank-k")
    return C
end

function Jabr._lsymm!(
    ws::Workspace{T},
    C::AbstractLayoutMatrix{T},
    A::AbstractLayoutMatrix{T},
    ucj::Bool,
    B::AbstractLayoutMatrix{T},
    btr::Bool,
    bcj::Bool,
    a::T,
    b::T,
    side_left::Bool,
    upper::Bool,
    herm::Bool,
    nt::Int,
) where {T}
    fp = _kp(T, Val(:symm))
    st = GC.@preserve ws C A B begin
        dc = Ref(_desc(C))
        da = Ref(_desc(A))
        db = Ref(_desc(B))
        @ccall gc_safe = true $fp(
            ws.ptr::Ptr{Cvoid},
            dc::Ref{_Mat},
            da::Ref{_Mat},
            Cint(upper)::Cint,
            Cint(herm)::Cint,
            Cint(ucj)::Cint,
            db::Ref{_Mat},
            _op(btr, bcj)::Cint,
            Ref(a)::Ref{T},
            Ref(b)::Ref{T},
            Cint(side_left)::Cint,
            nt::Csize_t,
        )::Cint
    end
    _check_status(st, herm ? "hemm" : "symm")
    return C
end

function Jabr._ltri!(
    ws::Workspace{T},
    A::AbstractLayoutMatrix{T},
    X::AbstractLayoutMatrix{T},
    a::T,
    side_left::Bool,
    upper::Bool,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    nt::Int,
    is_trmm::Bool,
) where {T}
    fp = is_trmm ? _kp(T, Val(:trmm)) : _kp(T, Val(:trsm))
    st = GC.@preserve ws A X begin
        da = Ref(_desc(A))
        dx = Ref(_desc(X))
        @ccall gc_safe = true $fp(
            ws.ptr::Ptr{Cvoid},
            da::Ref{_Mat},
            Cint(upper)::Cint,
            _op(tr, cj)::Cint,
            Cint(unit)::Cint,
            dx::Ref{_Mat},
            Ref(a)::Ref{T},
            Cint(side_left)::Cint,
            nt::Csize_t,
        )::Cint
    end
    _check_status(st, is_trmm ? "trmm" : "trsm")
    return X
end

# Workspace-first layout kernels on Zig workspaces:
#   Zig.gemm!(ws::Zig.Workspace, C, A, B, alpha, beta; transa, transb, threads), ...
function gemm! end
function gemm_nn! end
function gemm_nt! end
function gemm_tn! end
function gemm_tt! end
function syrk! end
function syrk_lower! end
function syrk_upper! end
function syr2k! end
function herk! end
function her2k! end
function symm! end
function hemm! end
function trmm! end
function trsm! end
function trsm_lower! end
function trsm_upper! end
Core.eval(@__MODULE__, Jabr._ws_kernel_defs(:Workspace))

include("zig_blas12.jl")

if Jabr._PREF_COMPILE_ZIG
    _ensure_zig_lib!()
end

function _init!()
    for r in _SYM_REFS
        r[] = C_NULL
    end
    _handle[] = C_NULL
    _type_mask[] = 0
    if isdefined(Jabr, :_ZIG_FACTOR_SYMS)
        lock(Jabr._ZIG_FACTOR_LOCK) do
            for r in values(Jabr._ZIG_FACTOR_SYMS)
                r[] = C_NULL
            end
        end
    end
    Jabr._PREF_COMPILE_ZIG && _ensure_zig_lib!()
    return nothing
end

end # module Zig
