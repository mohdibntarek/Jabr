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
`Float80`/`Float128` mirror Zig's `f80`/`f128` bit for bit; their arithmetic
is performed by the Zig library, so results match Zig exactly.

The library is `native/zig-out/lib/libjabr.$(Base.Libc.Libdl.dlext)` (build it
with `zig build lib` in `native/`), or the path in `ENV["JABR_LIB"]`.
[`Zig.isavailable()`](@ref) reports whether it can be loaded.
"""
module Zig

using ..Jabr: Jabr, AbstractLayoutMatrix, MemoryLayout, RowMajor, ColMajor

const _Libdl = Base.Libc.Libdl

# ---------------------------------------------------------------------------
# Library loading
# ---------------------------------------------------------------------------

const _handle = Ref{Ptr{Cvoid}}(C_NULL)
const _load_lock = ReentrantLock()

"""
    Zig.libpath() -> String

Path of the `libjabr` shared library that `Jabr.Zig` loads:
`ENV["JABR_LIB"]` if set, otherwise `native/zig-out/lib/libjabr.<ext>` in the
Jabr source tree.
"""
function libpath()
    p = get(ENV, "JABR_LIB", "")
    isempty(p) || return p
    return normpath(joinpath(@__DIR__, "..", "native", "zig-out", "lib",
                             "libjabr." * _Libdl.dlext))
end

function _load()
    h = _handle[]
    h != C_NULL && return h
    lock(_load_lock) do
        if _handle[] == C_NULL
            p = libpath()
            h2 = _Libdl.dlopen(p, _Libdl.RTLD_NOW; throw_error=false)
            h2 === nothing && throw(ErrorException(
                "Jabr.Zig: cannot load $p. Build it with `zig build lib` in Jabr's native/ directory (Zig 0.17), or set ENV[\"JABR_LIB\"]."))
            v = ccall(_Libdl.dlsym(h2, :jabr_version), Cint, ())
            v == 2 || throw(ErrorException("Jabr.Zig: $p has ABI version $v; expected 2 (rebuild with `zig build lib`)"))
            _handle[] = h2
        end
    end
    return _handle[]
end

"""
    Zig.isavailable() -> Bool

Whether the `libjabr` shared library can be loaded.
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
    p = _Libdl.dlsym(_load(), name)
    r[] = p
    return p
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
    for f in (:from_f64, :to_f64, :from_i64, :to_i64, :add, :sub, :mul, :div, :rem, :fma,
              :sqrt, :trunc, :floor, :ceil, :round, :cmp, :parse, :format)
        ref = Symbol(:_p_, t, :_, f)
        name = QuoteNode(Symbol("jabr_", t, "_", f))
        @eval const $ref = Ref{Ptr{Cvoid}}(C_NULL)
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
(::Type{F})(x::Union{Int8,Int16,Int32,UInt8,UInt16,UInt32}) where {F<:_ExtFloat} = F(Int64(x))
(::Type{F})(x::Integer) where {F<:_ExtFloat} =
    typemin(Int64) <= x <= typemax(Int64) ? F(Int64(x)) : parse(F, string(x))
(::Type{F})(x::BigFloat) where {F<:_ExtFloat} =
    isfinite(x) ? parse(F, string(x)) : F(Float64(x))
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
    (isfinite(x) && trunc(x) == x && F(-9.223372036854775808e18) <= x < F(9.223372036854775808e18)) ||
        throw(InexactError(:Int64, Int64, x))
    return ccall(_fp(F, Val(:to_i64)), Int64, (Ref{F},), x)
end
(::Type{I})(x::_ExtFloat) where {I<:Integer} = I(Int64(x))
Base.Bool(x::_ExtFloat) = iszero(x) ? false : x == one(x) ? true : throw(InexactError(:Bool, Bool, x))

function Base.parse(::Type{F}, s::AbstractString) where {F<:_ExtFloat}
    str = String(strip(s))
    out = Ref{F}()
    st = ccall(_fp(F, Val(:parse)), Cint, (Ptr{UInt8}, Csize_t, Ref{F}), str, sizeof(str), out)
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
    n = ccall(_fp(F, Val(:format)), Csize_t, (Ref{F}, Ptr{UInt8}, Csize_t), x, buf, length(buf))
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
Base.abs(a::F) where {F<:_ExtFloat} = reinterpret(F, reinterpret(UInt128, a) & ~_signmask(F))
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

@inline _cmp(a::F, b::F) where {F<:_ExtFloat} = ccall(_fp(F, Val(:cmp)), Cint, (Ref{F}, Ref{F}), a, b)
Base.:(==)(a::F, b::F) where {F<:_ExtFloat} = _cmp(a, b) == 0
Base.:<(a::F, b::F) where {F<:_ExtFloat} = _cmp(a, b) == -1
Base.:<=(a::F, b::F) where {F<:_ExtFloat} = (c = _cmp(a, b); c == -1 || c == 0)
Base.isless(a::F, b::F) where {F<:_ExtFloat} =
    isnan(a) ? false : isnan(b) ? true : (signbit(a) && !signbit(b) && iszero(a) && iszero(b)) || a < b
Base.isnan(a::_ExtFloat) = _cmp(a, a) == 2
Base.isinf(a::F) where {F<:_ExtFloat} = !isnan(a) && isnan(a - a)
Base.isfinite(a::F) where {F<:_ExtFloat} = !isnan(a - a)
Base.iszero(a::F) where {F<:_ExtFloat} = reinterpret(UInt128, abs(a)) == 0
Base.hash(x::_ExtFloat, h::UInt) = isfinite(x) && Float64(x) == x ? hash(Float64(x), h) : hash(reinterpret(UInt128, _canon(x)), h)

Base.zero(::Type{F}) where {F<:_ExtFloat} = reinterpret(F, UInt128(0))
Base.one(::Type{F}) where {F<:_ExtFloat} = F(1.0)
Base.precision(::Type{Float80}) = 64
Base.precision(::Type{Float128}) = 113
Base.eps(::Type{F}) where {F<:_ExtFloat} = F(2.0^(1 - precision(F)))
Base.floatmax(::Type{Float80}) = parse(Float80, "1.18973149535723176502e4932")
Base.floatmax(::Type{Float128}) = parse(Float128, "1.18973149535723176508575932662800702e4932")
Base.floatmin(::Type{Float80}) = parse(Float80, "3.36210314311209350626e-4932")
Base.floatmin(::Type{Float128}) = parse(Float128, "3.36210314311209350626267781732175260e-4932")
Base.typemax(::Type{F}) where {F<:_ExtFloat} = F(Inf)
Base.typemin(::Type{F}) where {F<:_ExtFloat} = F(-Inf)
Base.float(::Type{F}) where {F<:_ExtFloat} = F
Base.widen(::Type{Float80}) = Float128

Base.promote_rule(::Type{F}, ::Type{<:Union{Float16,Float32,Float64,Integer}}) where {F<:_ExtFloat} = F
Base.promote_rule(::Type{F}, ::Type{<:Rational}) where {F<:_ExtFloat} = F
Base.promote_rule(::Type{Float128}, ::Type{Float80}) = Float128
Base.promote_rule(::Type{BigFloat}, ::Type{<:_ExtFloat}) = BigFloat
Base.convert(::Type{F}, x::Real) where {F<:_ExtFloat} = F(x)
Base.convert(::Type{F}, x::F) where {F<:_ExtFloat} = x

# ---------------------------------------------------------------------------
# Supported element types and the matrix family
# ---------------------------------------------------------------------------

const _TYPES = ((Float16, "f16"), (Float32, "f32"), (Float64, "f64"), (Float80, "f80"),
                (Float128, "f128"), (ComplexF16, "c16"), (ComplexF32, "c32"),
                (ComplexF64, "c64"), (Complex{Float80}, "c80"), (Complex{Float128}, "c128"))

"""
    Zig.ScalarTypes

Union of the element types supported by the Zig kernels: `Float16`,
`Float32`, `Float64`, `Float80`, `Float128` and `Complex` of each.
"""
const ScalarTypes = Union{map(first, _TYPES)...}

_supported(::Type{T}) where {T} = T <: ScalarTypes && isconcretetype(T)

function _check_eltype(::Type{T}) where {T}
    _supported(T) || throw(ArgumentError(
        "Zig matrices support element types $(join(map(t -> string(t[1]), _TYPES), ", ")); got $T"))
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

    function LayoutMatrix{T,L}(mem::Memory{T}, offset::Int, rows::Int, cols::Int, ld::Int) where {T,L<:MemoryLayout}
        _check_eltype(T)
        Jabr._layout_check(L, mem, offset, rows, cols, ld,
                           L === RowMajor ? "Zig.RowMajorMatrix" : "Zig.ColMajorMatrix")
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
        st = ccall(_kp(T, Val(:workspace_create)), Cint, (Csize_t, Ref{Ptr{Cvoid}}),
                   max_threads, out)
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
    throw(ArgumentError("Zig $what: invalid argument (status $st)"))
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

function Jabr._lgemm!(ws::Workspace{T}, C::AbstractLayoutMatrix{T}, A::AbstractLayoutMatrix{T},
                      atr::Bool, acj::Bool, B::AbstractLayoutMatrix{T}, btr::Bool, bcj::Bool,
                      a::T, b::T, nt::Int) where {T}
    fp = _kp(T, Val(:gemm))
    st = GC.@preserve ws C A B begin
        dc = Ref(_desc(C)); da = Ref(_desc(A)); db = Ref(_desc(B))
        @ccall gc_safe = true $fp(ws.ptr::Ptr{Cvoid}, dc::Ref{_Mat}, da::Ref{_Mat},
                                  _op(atr, acj)::Cint, db::Ref{_Mat}, _op(btr, bcj)::Cint,
                                  Ref(a)::Ref{T}, Ref(b)::Ref{T}, nt::Csize_t)::Cint
    end
    _check_status(st, "gemm")
    return C
end

function Jabr._lrankk!(ws::Workspace{T}, C::AbstractLayoutMatrix{T}, upper::Bool, herm::Bool,
                       A::AbstractLayoutMatrix{T}, ltr::Bool, lcj::Bool,
                       B::Union{Nothing,AbstractLayoutMatrix{T}}, rtr::Bool, rcj::Bool,
                       a::T, b::T, nt::Int) where {T}
    fp = _kp(T, Val(:rankk))
    st = GC.@preserve ws C A B begin
        dc = Ref(_desc(C)); da = Ref(_desc(A))
        if B === nothing
            @ccall gc_safe = true $fp(ws.ptr::Ptr{Cvoid}, dc::Ref{_Mat}, Cint(upper)::Cint,
                                      Cint(herm)::Cint, da::Ref{_Mat}, _op(ltr, lcj)::Cint,
                                      C_NULL::Ptr{_Mat}, Cint(0)::Cint, Ref(a)::Ref{T},
                                      Ref(b)::Ref{T}, nt::Csize_t)::Cint
        else
            db = Ref(_desc(B))
            @ccall gc_safe = true $fp(ws.ptr::Ptr{Cvoid}, dc::Ref{_Mat}, Cint(upper)::Cint,
                                      Cint(herm)::Cint, da::Ref{_Mat}, _op(ltr, lcj)::Cint,
                                      db::Ref{_Mat}, _op(rtr, rcj)::Cint, Ref(a)::Ref{T},
                                      Ref(b)::Ref{T}, nt::Csize_t)::Cint
        end
    end
    _check_status(st, herm ? "rank-k (Hermitian)" : "rank-k")
    return C
end

function Jabr._lsymm!(ws::Workspace{T}, C::AbstractLayoutMatrix{T}, A::AbstractLayoutMatrix{T},
                      ucj::Bool, B::AbstractLayoutMatrix{T}, btr::Bool, bcj::Bool, a::T, b::T,
                      side_left::Bool, upper::Bool, herm::Bool, nt::Int) where {T}
    fp = _kp(T, Val(:symm))
    st = GC.@preserve ws C A B begin
        dc = Ref(_desc(C)); da = Ref(_desc(A)); db = Ref(_desc(B))
        @ccall gc_safe = true $fp(ws.ptr::Ptr{Cvoid}, dc::Ref{_Mat}, da::Ref{_Mat},
                                  Cint(upper)::Cint, Cint(herm)::Cint, Cint(ucj)::Cint,
                                  db::Ref{_Mat}, _op(btr, bcj)::Cint, Ref(a)::Ref{T},
                                  Ref(b)::Ref{T}, Cint(side_left)::Cint, nt::Csize_t)::Cint
    end
    _check_status(st, herm ? "hemm" : "symm")
    return C
end

function Jabr._ltri!(ws::Workspace{T}, A::AbstractLayoutMatrix{T}, X::AbstractLayoutMatrix{T},
                     a::T, side_left::Bool, upper::Bool, tr::Bool, cj::Bool,
                     unit::Bool, nt::Int, is_trmm::Bool) where {T}
    fp = is_trmm ? _kp(T, Val(:trmm)) : _kp(T, Val(:trsm))
    st = GC.@preserve ws A X begin
        da = Ref(_desc(A)); dx = Ref(_desc(X))
        @ccall gc_safe = true $fp(ws.ptr::Ptr{Cvoid}, da::Ref{_Mat}, Cint(upper)::Cint,
                                  _op(tr, cj)::Cint, Cint(unit)::Cint, dx::Ref{_Mat},
                                  Ref(a)::Ref{T}, Cint(side_left)::Cint, nt::Csize_t)::Cint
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

end # module Zig
