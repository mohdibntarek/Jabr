# Bridges from `Jabr.BLAS` to the Zig level-1/2 kernels and GEMMT (C ABI
# `jabr_<t>_<op>` with `jabr_vector`/`jabr_matrix` descriptors). Included
# inside `module Zig`.

"Returned by `_blas1`/`_blas2` when an argument cannot be passed to Zig."
struct _NoZig end
const _NOZIG = _NoZig()

for (T, t) in _TYPES
    for f in (
        :gemmt,
        :dotu,
        :dotc,
        :nrm2,
        :asum,
        :iamax,
        :axpy,
        :axpby,
        :scal,
        :copy,
        :swap,
        :rot,
        :rotg,
        :gemv,
        :gbmv,
        :symv,
        :sbmv,
        :spmv,
        :trmv,
        :trsv,
        :tbmv,
        :tbsv,
        :tpmv,
        :tpsv,
        :ger,
        :syr,
        :spr,
        :syr2,
        :spr2,
        :spmm,
        :tpmm,
        :tpsm,
    )
        ref = Symbol(:_p_, t, :_, f)
        name = QuoteNode(Symbol("jabr_", t, "_", f))
        @eval const $ref = Ref{Ptr{Cvoid}}(C_NULL)
        push!(_SYM_REFS, getfield(@__MODULE__, ref))
        @eval @inline _kp(::Type{$T}, ::Val{$(QuoteNode(f))}) = _sym($ref, $name)
    end
end

# `jabr_vector` descriptor: `data` is the lowest-addressed element.
struct _Vec
    data::Ptr{Cvoid}
    len::Csize_t
    inc::Cssize_t
end

function _vdesc(x)
    _vdesc_ok(x) || return nothing
    return _vdesc_unchecked(x)
end
# Whether `_vdesc(x)` describes `x`: uniformly spaced, and a zero stride
# (one element repeated) only for one element.
function _vdesc_ok(x)
    f = _vfirst(x)
    return f !== nothing && (length(x) <= 1 || f[2] != 0)
end
function _vdesc_unchecked(x)
    T = eltype(x)
    n = length(x)
    n == 0 && return _Vec(C_NULL, 0, 1)
    p, s = _vfirst(x)
    s == 0 && (s = 1)
    s < 0 && (p += (n - 1) * s * sizeof(T))
    return _Vec(Ptr{Cvoid}(p), n, s)
end

# Zig matrices, and the vectors over them the level-1 API passes (`vec(A)`
# and range views of it).
_zig_backed(::LayoutMatrix) = true
_zig_backed(::LayoutVector) = true
_zig_backed(a::Base.ReshapedArray{<:Any,1}) = _zig_backed(parent(a))
function _zig_backed(
    a::SubArray{<:Any,1,<:Base.ReshapedArray{<:Any,1},<:Tuple{AbstractRange{Int}}}
)
    return _zig_backed(parent(a))
end
_zig_backed(_) = false

# `vec` of a layout matrix, and range views of it: how the `Jabr.BLAS`
# level-1 API passes matrices (elements in column-major order).
const _LayoutVec{T} = Base.ReshapedArray{T,1,<:AbstractLayoutMatrix{T}}
const _LayoutVecView{T} = SubArray{T,1,<:_LayoutVec{T},<:Tuple{AbstractRange{Int}}}

# Element steps of a layout matrix: (down a column, along a row).
function _steps(A::AbstractLayoutMatrix)
    d = _desc(A)
    ld = Int(d.ld)
    return d.layout == 1 ? (1, ld) : (ld, 1)
end

# Address of `x[1]` and the stride (in elements) when the elements of `x` are
# uniformly spaced in memory, else `nothing`.
_vfirst(x) = x isa StridedVector ? (pointer(x), stride(x, 1)) : nothing
# Rows, columns and their ranges of layout matrices (`view(A, :, j)`, ...).
const _LayoutLine{T} = SubArray{
    T,
    1,
    <:AbstractLayoutMatrix{T},
    <:Tuple{Union{Int,AbstractRange{Int}},Union{Int,AbstractRange{Int}}},
}
_vfirst(x::_LayoutLine) = (pointer(x), stride(x, 1))
_vfirst(x::LayoutVector) = (pointer(x), x.inc)
# Range views of Zig vectors (BLAS `n, x, incx` forms, negative steps too).
const _ZigVecView{T} = SubArray{T,1,<:LayoutVector{T},<:Tuple{AbstractRange{Int}}}
function _vfirst(x::_ZigVecView)
    v = parent(x)
    r = only(parentindices(x))
    return (pointer(v) + (first(r) - 1) * v.inc * sizeof(eltype(x)), v.inc * step(r))
end
function _vfirst(x::_LayoutVec)
    A = parent(x)
    m, n = size(A)
    rs, cs = _steps(A)
    s = if n <= 1
        rs
    elseif m <= 1
        cs
    elseif cs == m * rs
        rs
    else
        return nothing
    end
    return (pointer(A), s)
end
function _vfirst(x::_LayoutVecView)
    f = _vfirst(parent(x))
    f === nothing && return nothing
    p, s = f
    r = only(parentindices(x))
    return (p + (first(r) - 1) * s * sizeof(eltype(x)), s * step(r))
end

# Element `k` of a level-1 vector: (address, stride to element `k+1`,
# elements from `k` on (forward) and up to `k` (backward) at that stride).
# `typemax(Int)` runs: uniformly spaced throughout.
const _UNIFORM = typemax(Int)
function _vrun(x, k::Int)
    p, s = _vfirst(x)
    s == 0 && (s = 1)   # one element (`_runnable`)
    return (p + (k - 1) * s * sizeof(eltype(x)), s, _UNIFORM, _UNIFORM)
end
function _vrun(x::_LayoutVec, k::Int)
    f = _vfirst(x)
    f === nothing ||
        return (f[1] + (k - 1) * f[2] * sizeof(eltype(x)), f[2], _UNIFORM, _UNIFORM)
    A = parent(x)
    m = size(A, 1)
    rs, cs = _steps(A)
    i, j = (k - 1) % m + 1, (k - 1) ÷ m + 1
    p = pointer(A) + ((i - 1) * rs + (j - 1) * cs) * sizeof(eltype(x))
    return (p, rs, m - i + 1, i)
end
function _vrun(x::_LayoutVecView, k::Int)
    r = only(parentindices(x))
    t = step(r)
    t == 0 && (t = 1)   # one element (`_runnable`)
    p, s, fwd, back = _vrun(parent(x), first(r) + (k - 1) * t)
    room = t > 0 ? fwd : back
    run = room == _UNIFORM ? _UNIFORM : (room - 1) ÷ abs(t) + 1
    return (p, s * t, run, _UNIFORM)
end
_l1_shaped(a) = _zig_shaped(a) || _runnable(a)

# Level-1 vectors `_vrun` can address (a zero stride is not a vector).
function _runnable(x)
    x isa _LayoutVec && return true
    # A zero step repeats one element: not a vector the kernels take.
    x isa _LayoutVecView && return length(x) <= 1 || step(only(parentindices(x))) != 0
    f = _vfirst(x)
    return f !== nothing && (length(x) <= 1 || f[2] != 0)
end

function _mdesc(A)
    A isa AbstractLayoutMatrix && return _desc(A)
    A isa StridedMatrix || return nothing
    r, c = size(A)
    (r == 0 || c == 0) && return _Mat(C_NULL, r, c, max(r, 1), Cint(1))
    s1, s2 = strides(A)
    p = Ptr{Cvoid}(pointer(A))
    c == 1 && s1 == 1 && return _Mat(p, r, c, r, Cint(1))
    r == 1 && s2 == 1 && return _Mat(p, r, c, c, Cint(0))
    s1 == 1 && s2 >= r && return _Mat(p, r, c, s2, Cint(1))
    s2 == 1 && s1 >= c && return _Mat(p, r, c, s1, Cint(0))
    return nothing
end

# Contiguous packed triangle.
function _pdesc(AP)
    f = _vfirst(AP)
    f === nothing && return nothing
    length(AP) == 0 && return C_NULL
    f[2] == 1 || return nothing
    return Ptr{Cvoid}(f[1])
end

function _conv(::Type{T}, a) where {T}
    return (a isa Number && (T <: Complex || isreal(a))) ? convert(T, a) : nothing
end

# The common element type when the Zig kernels can take these (Zig) arrays,
# else `nothing` (the caller raises the `_no_kernel` error). Without a
# library, or for an element type it lacks, the load/"not compiled" error.
@inline _eltype_of(arrays::Vararg{Any,N}) where {N} = _eltype_of(_zig_shaped, arrays...)
# `shaped(a)`: whether the kernels of the caller take `a` (level 1 also
# takes the vectors it splits into uniformly spaced runs).
@inline function _eltype_of(shaped::F, arrays::Vararg{Any,N}) where {F<:Function,N}
    # Fast path, inlined so the arrays are not boxed into a call.
    T = eltype(first(arrays))
    _compiled(T) && all(a -> eltype(a) === T, arrays) && return T
    return _eltype_of_slow(shaped, arrays...)
end
@noinline function _eltype_of_slow(shaped::F, arrays::Vararg{Any,N}) where {F,N}
    T = eltype(first(arrays))
    _abi_supported(T) || return nothing
    all(a -> eltype(a) === T, arrays) || return nothing
    all(shaped, arrays) || return nothing
    if !_quick_load()
        # Report how to build the library (`_load` also notices one built
        # since).
        _load()
    end
    _compiled(T) && return T
    return _not_compiled(T)
end

# Zig matrices run only the Zig kernels: the error for a call they cannot
# take (after reporting a missing library or element type).
@noinline function _no_kernel(name::AbstractString, args...)
    arrays = filter(a -> a isa AbstractArray, args)
    _quick_load() || _load()
    Ts = unique(map(eltype, arrays))
    why = if length(Ts) > 1
        "the element types differ ($(join(Ts, ", "))); convert the arguments to one type"
    elseif !isempty(Ts) && !_abi_supported(Ts[1])
        "element type $(Ts[1]) is not a Zig type"
    elseif !isempty(Ts) && !_compiled(Ts[1])
        return _not_compiled(Ts[1])
    elseif any(a -> a isa Number && !isreal(a), args) && !isempty(Ts) && !(Ts[1] <: Complex)
        "a complex scalar cannot scale a real matrix"
    else
        "an argument is not a strided or layout array they take (got " *
        join(map(typeof, arrays), ", ") *
        "); copy it into a Zig matrix first"
    end
    return throw(
        ArgumentError(
            "Jabr.Zig: `$name` on Zig matrices runs only on the Zig kernels, which " *
            "cannot take these arguments: $why.",
        ),
    )
end

# ---------------------------------------------------------------------------
# Level 1
# ---------------------------------------------------------------------------

function _blas1(::Val{op}, args::Vararg{Any,N}) where {op,N}
    vecs = filter(a -> a isa AbstractArray, args)
    T = _eltype_of(_l1_shaped, vecs...)
    T === nothing && return _NOZIG
    # Concrete descriptors (no `Union{Nothing,_Vec}` tuple: a dynamic call).
    all(_vdesc_ok, vecs) &&
        return _z1(T, real(T), Val(op), args, vecs, map(_vdesc_unchecked, vecs))
    # Matrices whose elements are not uniformly spaced (row-major, padded
    # columns) and strided views of them: one Zig call per uniform run (a
    # column, or shorter for views stepping across columns).
    all(_runnable, vecs) || return _NOZIG
    all(v -> length(v) == length(vecs[1]), vecs) || return _NOZIG
    return _z1_runs(T, real(T), Val(op), args, vecs)
end

# The arguments were checked above (lengths, strides), so no call can fail
# part way and leave a destination partly updated.
function _z1_runs(::Type{T}, ::Type{R}, ::Val{op}, args, vecs) where {T,R,op}
    n = length(vecs[1])
    acc = zero(op === :dotu || op === :dotc ? T : R)
    best, bestv = 0, zero(R)
    r = _NOZIG
    k = 1
    GC.@preserve vecs while k <= n
        runs = map(v -> _vrun(v, k), vecs)
        len = min(n - k + 1, minimum(x -> x[3], runs))
        ds = map(runs) do (p, s)
            s < 0 && (p += (len - 1) * s * sizeof(T))
            _Vec(Ptr{Cvoid}(p), len, s)
        end
        r = _z1(T, R, Val(op), args, vecs, ds)
        r === _NOZIG && return _NOZIG   # unconvertible scalars: before any update
        if op === :dotu || op === :dotc || op === :asum
            acc += r
        elseif op === :nrm2
            # NaN wins over Inf, as in a single scan (`hypot` prefers Inf).
            acc = (isnan(acc) || isnan(r)) ? R(NaN) : hypot(acc, r)
        elseif op === :iamax
            # The first maximal |re| + |im|, as one scan would find it: a run
            # whose scan started at a NaN is rescanned from `bestv`.
            v = _abs1(vecs[1][k - 1 + r])
            if k == 1
                best, bestv = r, v
            elseif isnan(v)
                for q in k:(k + len - 1)
                    a = _abs1(vecs[1][q])
                    a > bestv && ((best, bestv) = (q, a))
                end
            elseif v > bestv
                best, bestv = k - 1 + r, v
            end
        end
        k += len
    end
    (op === :dotu || op === :dotc || op === :asum || op === :nrm2) && return acc
    op === :iamax && return best
    return r
end
_abs1(v) = abs(real(v)) + abs(imag(v))

function _z1(::Type{T}, ::Type{R}, ::Val{op}, args, vecs, ds) where {T,R,op}
    GC.@preserve vecs begin
        if op === :dotu || op === :dotc
            length(vecs[1]) == length(vecs[2]) || throw(
                DimensionMismatch(
                    "dot: x has length $(length(vecs[1])), y has length $(length(vecs[2]))",
                ),
            )
            out = Ref{T}()
            fp = op === :dotu ? _kp(T, Val(:dotu)) : _kp(T, Val(:dotc))
            st = @ccall gc_safe = true $fp(
                Ref(ds[1])::Ref{_Vec}, Ref(ds[2])::Ref{_Vec}, out::Ref{T}
            )::Cint
            _check_status(st, op)
            return out[]
        elseif op === :nrm2 || op === :asum
            out = Ref{R}()
            fp = op === :nrm2 ? _kp(T, Val(:nrm2)) : _kp(T, Val(:asum))
            st = @ccall gc_safe = true $fp(Ref(ds[1])::Ref{_Vec}, out::Ref{R})::Cint
            _check_status(st, op)
            return out[]
        elseif op === :iamax
            out = Ref{Csize_t}()
            fp = _kp(T, Val(:iamax))
            st = @ccall gc_safe = true $fp(Ref(ds[1])::Ref{_Vec}, out::Ref{Csize_t})::Cint
            _check_status(st, "iamax")
            return Int(out[])
        elseif op === :scal!
            a = _conv(T, args[1])
            a === nothing && return _NOZIG
            fp = _kp(T, Val(:scal))
            st = @ccall gc_safe = true $fp(Ref(a)::Ref{T}, Ref(ds[1])::Ref{_Vec})::Cint
            _check_status(st, "scal")
            return nothing
        elseif op === :copy!
            # args = (y, x)
            fp = _kp(T, Val(:copy))
            st = @ccall gc_safe = true $fp(
                Ref(ds[2])::Ref{_Vec}, Ref(ds[1])::Ref{_Vec}
            )::Cint
            _check_status(st, "copy")
            return nothing
        elseif op === :swap!
            fp = _kp(T, Val(:swap))
            st = @ccall gc_safe = true $fp(
                Ref(ds[1])::Ref{_Vec}, Ref(ds[2])::Ref{_Vec}
            )::Cint
            _check_status(st, "swap")
            return nothing
        elseif op === :rot!
            c = _conv(R, args[3])
            s = _conv(T, args[4])
            (c === nothing || s === nothing) && return _NOZIG
            fp = _kp(T, Val(:rot))
            st = @ccall gc_safe = true $fp(
                Ref(ds[1])::Ref{_Vec}, Ref(ds[2])::Ref{_Vec}, Ref(c)::Ref{R}, Ref(s)::Ref{T}
            )::Cint
            _check_status(st, "rot")
            return nothing
        elseif op === :axpy!
            a = _conv(T, args[1])
            a === nothing && return _NOZIG
            fp = _kp(T, Val(:axpy))
            st = @ccall gc_safe = true $fp(
                Ref(a)::Ref{T}, Ref(ds[1])::Ref{_Vec}, Ref(ds[2])::Ref{_Vec}
            )::Cint
            _check_status(st, "axpy")
            return nothing
        elseif op === :axpby!
            a = _conv(T, args[1])
            b = _conv(T, args[3])
            (a === nothing || b === nothing) && return _NOZIG
            fp = _kp(T, Val(:axpby))
            st = @ccall gc_safe = true $fp(
                Ref(a)::Ref{T}, Ref(ds[1])::Ref{_Vec}, Ref(b)::Ref{T}, Ref(ds[2])::Ref{_Vec}
            )::Cint
            _check_status(st, "axpby")
            return nothing
        end
    end
    return _NOZIG
end

# ---------------------------------------------------------------------------
# Level 2
# ---------------------------------------------------------------------------

function _blas2(::Val{kind}, args::Vararg{Any,N}) where {kind,N}
    T = _eltype_of(filter(a -> a isa AbstractArray, args)...)
    T === nothing && return _NOZIG
    return _z2(T, Val(kind), args...)
end

function _z2(::Type{T}, ::Val{kind}, args::Vararg{Any,N}) where {T,kind,N}
    if kind === :gemv
        y, A, m, n, x, a, b, tr, cj, kl, ku = args
        dA = _mdesc(A)
        dx = _vdesc(x)
        dy = _vdesc(y)
        (dA === nothing || dx === nothing || dy === nothing) && return _NOZIG
        GC.@preserve A x y begin
            if kl < 0
                fp = _kp(T, Val(:gemv))
                st = @ccall gc_safe = true $fp(
                    Ref(dA)::Ref{_Mat},
                    _op(tr, cj)::Cint,
                    Ref(dx)::Ref{_Vec},
                    Ref(dy)::Ref{_Vec},
                    Ref(T(a))::Ref{T},
                    Ref(T(b))::Ref{T},
                )::Cint
            else
                fp = _kp(T, Val(:gbmv))
                st = @ccall gc_safe = true $fp(
                    Ref(dA)::Ref{_Mat},
                    m::Csize_t,
                    kl::Csize_t,
                    ku::Csize_t,
                    _op(tr, cj)::Cint,
                    Ref(dx)::Ref{_Vec},
                    Ref(dy)::Ref{_Vec},
                    Ref(T(a))::Ref{T},
                    Ref(T(b))::Ref{T},
                )::Cint
            end
        end
        _check_status(st, "gemv")
        return nothing  # (a struct result would be boxed)
    elseif kind === :symv
        y, A, n, upper, herm, x, a, b, k, packed, cja = args
        dx = _vdesc(x)
        dy = _vdesc(y)
        (dx === nothing || dy === nothing) && return _NOZIG
        if packed
            p = _pdesc(A)
            p === nothing && return _NOZIG
            GC.@preserve A x y begin
                fp = _kp(T, Val(:spmv))
                st = @ccall gc_safe = true $fp(
                    p::Ptr{Cvoid},
                    n::Csize_t,
                    Cint(upper)::Cint,
                    Cint(herm)::Cint,
                    Cint(cja)::Cint,
                    Ref(dx)::Ref{_Vec},
                    Ref(dy)::Ref{_Vec},
                    Ref(T(a))::Ref{T},
                    Ref(T(b))::Ref{T},
                )::Cint
            end
        else
            dA = _mdesc(A)
            dA === nothing && return _NOZIG
            GC.@preserve A x y begin
                if k < 0
                    fp = _kp(T, Val(:symv))
                    st = @ccall gc_safe = true $fp(
                        Ref(dA)::Ref{_Mat},
                        Cint(upper)::Cint,
                        Cint(herm)::Cint,
                        Cint(cja)::Cint,
                        Ref(dx)::Ref{_Vec},
                        Ref(dy)::Ref{_Vec},
                        Ref(T(a))::Ref{T},
                        Ref(T(b))::Ref{T},
                    )::Cint
                else
                    fp = _kp(T, Val(:sbmv))
                    st = @ccall gc_safe = true $fp(
                        Ref(dA)::Ref{_Mat},
                        k::Csize_t,
                        Cint(upper)::Cint,
                        Cint(herm)::Cint,
                        Cint(cja)::Cint,
                        Ref(dx)::Ref{_Vec},
                        Ref(dy)::Ref{_Vec},
                        Ref(T(a))::Ref{T},
                        Ref(T(b))::Ref{T},
                    )::Cint
                end
            end
        end
        _check_status(st, herm ? "hemv" : "symv")
        return nothing  # (a struct result would be boxed)
    elseif kind === :tri
        A, n, upper, tr, cj, unit, x, k, packed, solve = args
        dx = _vdesc(x)
        dx === nothing && return _NOZIG
        if packed
            p = _pdesc(A)
            p === nothing && return _NOZIG
            GC.@preserve A x begin
                fp = solve ? _kp(T, Val(:tpsv)) : _kp(T, Val(:tpmv))
                st = @ccall gc_safe = true $fp(
                    p::Ptr{Cvoid},
                    n::Csize_t,
                    Cint(upper)::Cint,
                    _op(tr, cj)::Cint,
                    Cint(unit)::Cint,
                    Ref(dx)::Ref{_Vec},
                )::Cint
            end
        else
            dA = _mdesc(A)
            dA === nothing && return _NOZIG
            GC.@preserve A x begin
                if k < 0
                    fp = solve ? _kp(T, Val(:trsv)) : _kp(T, Val(:trmv))
                    st = @ccall gc_safe = true $fp(
                        Ref(dA)::Ref{_Mat},
                        Cint(upper)::Cint,
                        _op(tr, cj)::Cint,
                        Cint(unit)::Cint,
                        Ref(dx)::Ref{_Vec},
                    )::Cint
                else
                    fp = solve ? _kp(T, Val(:tbsv)) : _kp(T, Val(:tbmv))
                    st = @ccall gc_safe = true $fp(
                        Ref(dA)::Ref{_Mat},
                        k::Csize_t,
                        Cint(upper)::Cint,
                        _op(tr, cj)::Cint,
                        Cint(unit)::Cint,
                        Ref(dx)::Ref{_Vec},
                    )::Cint
                end
            end
        end
        _check_status(st, solve ? "trsv" : "trmv")
        return nothing  # (a struct result would be boxed)
    elseif kind === :ger
        A, m, n, x, y, a, cjy = args
        dA = _mdesc(A)
        dx = _vdesc(x)
        dy = _vdesc(y)
        (dA === nothing || dx === nothing || dy === nothing) && return _NOZIG
        GC.@preserve A x y begin
            fp = _kp(T, Val(:ger))
            st = @ccall gc_safe = true $fp(
                Ref(dA)::Ref{_Mat},
                Ref(dx)::Ref{_Vec},
                Ref(dy)::Ref{_Vec},
                Ref(T(a))::Ref{T},
                Cint(cjy)::Cint,
            )::Cint
        end
        _check_status(st, "ger")
        return nothing  # (a struct result would be boxed)
    elseif kind === :syr || kind === :syr2
        two = kind === :syr2
        if two
            A, n, upper, herm, x, y, a, packed = args
        else
            A, n, upper, herm, x, a, packed = args
            y = x
        end
        dx = _vdesc(x)
        dy = _vdesc(y)
        (dx === nothing || dy === nothing) && return _NOZIG
        if packed
            p = _pdesc(A)
            p === nothing && return _NOZIG
            GC.@preserve A x y begin
                if two
                    fp = _kp(T, Val(:spr2))
                    st = @ccall gc_safe = true $fp(
                        p::Ptr{Cvoid},
                        n::Csize_t,
                        Cint(upper)::Cint,
                        Cint(herm)::Cint,
                        Ref(dx)::Ref{_Vec},
                        Ref(dy)::Ref{_Vec},
                        Ref(T(a))::Ref{T},
                    )::Cint
                else
                    fp = _kp(T, Val(:spr))
                    st = @ccall gc_safe = true $fp(
                        p::Ptr{Cvoid},
                        n::Csize_t,
                        Cint(upper)::Cint,
                        Cint(herm)::Cint,
                        Ref(dx)::Ref{_Vec},
                        Ref(T(a))::Ref{T},
                    )::Cint
                end
            end
        else
            dA = _mdesc(A)
            dA === nothing && return _NOZIG
            GC.@preserve A x y begin
                if two
                    fp = _kp(T, Val(:syr2))
                    st = @ccall gc_safe = true $fp(
                        Ref(dA)::Ref{_Mat},
                        Cint(upper)::Cint,
                        Cint(herm)::Cint,
                        Ref(dx)::Ref{_Vec},
                        Ref(dy)::Ref{_Vec},
                        Ref(T(a))::Ref{T},
                    )::Cint
                else
                    fp = _kp(T, Val(:syr))
                    st = @ccall gc_safe = true $fp(
                        Ref(dA)::Ref{_Mat},
                        Cint(upper)::Cint,
                        Cint(herm)::Cint,
                        Ref(dx)::Ref{_Vec},
                        Ref(T(a))::Ref{T},
                    )::Cint
                end
            end
        end
        _check_status(st, kind)
        return nothing  # (a struct result would be boxed)
    end
    return _NOZIG
end

# ---------------------------------------------------------------------------
# GEMMT
# ---------------------------------------------------------------------------

function Jabr._lgemmt!(
    ws::Workspace{T},
    C::AbstractLayoutMatrix{T},
    upper::Bool,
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
    fp = _kp(T, Val(:gemmt))
    st = GC.@preserve ws C A B begin
        dc = Ref(_desc(C))
        da = Ref(_desc(A))
        db = Ref(_desc(B))
        @ccall gc_safe = true $fp(
            ws.ptr::Ptr{Cvoid},
            dc::Ref{_Mat},
            Cint(upper)::Cint,
            da::Ref{_Mat},
            _op(atr, acj)::Cint,
            db::Ref{_Mat},
            _op(btr, bcj)::Cint,
            Ref(a)::Ref{T},
            Ref(b)::Ref{T},
            nt::Csize_t,
        )::Cint
    end
    _check_status(st, "gemmt")
    return C
end

# ---------------------------------------------------------------------------
# Packed matrix × dense matrix (jabr_<t>_spmm / tpmm / tpsm)
# ---------------------------------------------------------------------------

# C = a*S*B + b*C (left) or a*B*S + b*C; returns false when an operand cannot
# be described to Zig.
function _spmm!(C, AP, n::Int, upper::Bool, herm::Bool, cja::Bool, B, a, b, left::Bool)
    T = _eltype_of(C, AP, B)
    T === nothing && return false
    return _spmm_t!(T, C, AP, n, upper, herm, cja, B, a, b, left)
end
function _spmm_t!(::Type{T}, C, AP, n, upper, herm, cja, B, a, b, left) where {T}
    p = _pdesc(AP)
    dB = _mdesc(B)
    dC = _mdesc(C)
    (p === nothing || dB === nothing || dC === nothing) && return false
    st = GC.@preserve AP B C begin
        fp = _kp(T, Val(:spmm))
        @ccall gc_safe = true $fp(
            p::Ptr{Cvoid},
            n::Csize_t,
            Cint(upper)::Cint,
            Cint(herm)::Cint,
            Cint(cja)::Cint,
            Ref(dB)::Ref{_Mat},
            Ref(dC)::Ref{_Mat},
            Ref(T(a))::Ref{T},
            Ref(T(b))::Ref{T},
            Cint(left)::Cint,
        )::Cint
    end
    _check_status(st, herm ? "hpmm" : "spmm")
    return true
end

# X = a*op(T)*X / a*X*op(T), or the in-place solve.
function _tpmm!(
    X, AP, n::Int, upper::Bool, tr::Bool, cj::Bool, unit::Bool, a, left::Bool, solve::Bool
)
    T = _eltype_of(X, AP)
    T === nothing && return false
    return _tpmm_t!(T, X, AP, n, upper, tr, cj, unit, a, left, solve)
end
function _tpmm_t!(::Type{T}, X, AP, n, upper, tr, cj, unit, a, left, solve) where {T}
    p = _pdesc(AP)
    dX = _mdesc(X)
    (p === nothing || dX === nothing) && return false
    st = GC.@preserve AP X begin
        fp = solve ? _kp(T, Val(:tpsm)) : _kp(T, Val(:tpmm))
        @ccall gc_safe = true $fp(
            p::Ptr{Cvoid},
            n::Csize_t,
            Cint(upper)::Cint,
            _op(tr, cj)::Cint,
            Cint(unit)::Cint,
            Ref(dX)::Ref{_Mat},
            Ref(T(a))::Ref{T},
            Cint(left)::Cint,
        )::Cint
    end
    _check_status(st, solve ? "tpsm" : "tpmm")
    return true
end
