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
    f = _vfirst(x)
    f === nothing && return nothing
    T = eltype(x)
    n = length(x)
    n == 0 && return _Vec(C_NULL, 0, 1)
    p, s = f
    s == 0 && return nothing
    s < 0 && (p += (n - 1) * s * sizeof(T))
    return _Vec(Ptr{Cvoid}(p), n, s)
end

# Zig matrices, and the vectors over them the level-1 API passes (`vec(A)`
# and range views of it).
_zig_backed(::LayoutMatrix) = true
_zig_backed(a::Base.ReshapedArray{<:Any,1}) = _zig_backed(parent(a))
_zig_backed(a::SubArray{<:Any,1,<:Base.ReshapedArray{<:Any,1}}) = _zig_backed(parent(a))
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

# Descriptor of elements `(j-1)*m+1 : j*m` of `x`: column `j` of a layout
# matrix, otherwise a slice of a uniformly spaced vector.
function _vchunk(x, j::Int, m::Int)
    T = eltype(x)
    if x isa _LayoutVec && _vfirst(x) === nothing
        A = parent(x)
        rs, cs = _steps(A)
        return _Vec(Ptr{Cvoid}(pointer(A) + (j - 1) * cs * sizeof(T)), m, rs)
    end
    p, s = _vfirst(x)
    p += (j - 1) * m * s * sizeof(T)
    s < 0 && (p += (m - 1) * s * sizeof(T))
    return _Vec(Ptr{Cvoid}(p), m, s)
end

# Rows of the layout matrices whose `vec` is not uniformly spaced (all must
# agree: they are processed a column at a time), or 0 when the arguments
# cannot be split that way.
function _chunk_rows(vecs)
    m = 0
    for v in vecs
        _vfirst(v) === nothing || continue
        v isa _LayoutVec || return 0
        r = size(parent(v), 1)
        (m == 0 || m == r) || return 0
        m = r
    end
    return m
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
    AP isa StridedVector || return nothing
    length(AP) == 0 && return C_NULL
    stride(AP, 1) == 1 || return nothing
    return Ptr{Cvoid}(pointer(AP))
end

function _conv(::Type{T}, a) where {T}
    return (a isa Number && (T <: Complex || isreal(a))) ? convert(T, a) : nothing
end

# The common element type when the Zig kernels can take these arrays, else
# `nothing` (the caller falls back to Julia). An ABI type missing from the
# loaded library throws the "not compiled" error instead when the arrays are
# ones the kernels take: the Zig backend was requested, so silently running
# Julia would hide it.
@inline function _eltype_of(arrays::Vararg{Any,N}) where {N}
    # Fast path, inlined so the arrays are not boxed into a call.
    T = eltype(first(arrays))
    _compiled(T) && all(a -> eltype(a) === T, arrays) && return T
    return _eltype_of_slow(arrays...)
end
@noinline function _eltype_of_slow(arrays::Vararg{Any,N}) where {N}
    if !_quick_load()
        # Without a library, Zig operands report how to build it (as their
        # Level-3 calls do; `_load` also notices a library built since);
        # plain arrays fall back to Julia.
        any(_zig_backed, arrays) || return nothing
        _load()
    end
    T = eltype(first(arrays))
    _abi_supported(T) || return nothing
    all(a -> eltype(a) === T, arrays) || return nothing
    _compiled(T) && return T
    all(_zig_shaped, arrays) || return nothing
    return _not_compiled(T)
end

# ---------------------------------------------------------------------------
# Level 1
# ---------------------------------------------------------------------------

function _blas1(::Val{op}, args::Vararg{Any,N}) where {op,N}
    vecs = filter(a -> a isa AbstractArray, args)
    T = _eltype_of(vecs...)
    T === nothing && return _NOZIG
    ds = map(_vdesc, vecs)
    any(isnothing, ds) || return _z1(T, real(T), Val(op), args, vecs, ds)
    # Matrices whose elements are not uniformly spaced (row-major, or
    # column-major with padding): one Zig call per column.
    m = _chunk_rows(vecs)
    m == 0 && return _NOZIG
    all(v -> length(v) == length(vecs[1]), vecs) || return _NOZIG
    return _z1_chunks(T, real(T), Val(op), args, vecs, m)
end

function _z1_chunks(::Type{T}, ::Type{R}, ::Val{op}, args, vecs, m) where {T,R,op}
    acc = zero(op === :dotu || op === :dotc ? T : R)
    best, bestv = 0, zero(R)
    r = _NOZIG
    GC.@preserve vecs for j in 1:(length(vecs[1]) ÷ m)
        r = _z1(T, R, Val(op), args, vecs, map(v -> _vchunk(v, j, m), vecs))
        r === _NOZIG && return _NOZIG   # unconvertible scalars: before any update
        if op === :dotu || op === :dotc || op === :asum
            acc += r
        elseif op === :nrm2
            acc = hypot(acc, r)
        elseif op === :iamax
            # The first maximal |re| + |im|, as one scan would find it: a
            # column whose scan started at a NaN is rescanned from `bestv`.
            k0 = (j - 1) * m
            v = _abs1(vecs[1][k0 + r])
            if j == 1
                best, bestv = k0 + r, v
            elseif isnan(v)
                for k in (k0 + 1):(k0 + m)
                    a = _abs1(vecs[1][k])
                    a > bestv && ((best, bestv) = (k, a))
                end
            elseif v > bestv
                best, bestv = k0 + r, v
            end
        end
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
            _check_status(st, string(op))
            return out[]
        elseif op === :nrm2 || op === :asum
            out = Ref{R}()
            fp = op === :nrm2 ? _kp(T, Val(:nrm2)) : _kp(T, Val(:asum))
            st = @ccall gc_safe = true $fp(Ref(ds[1])::Ref{_Vec}, out::Ref{R})::Cint
            _check_status(st, string(op))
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
            return args[2]
        elseif op === :copy!
            # args = (y, x)
            fp = _kp(T, Val(:copy))
            st = @ccall gc_safe = true $fp(
                Ref(ds[2])::Ref{_Vec}, Ref(ds[1])::Ref{_Vec}
            )::Cint
            _check_status(st, "copy")
            return args[1]
        elseif op === :swap!
            fp = _kp(T, Val(:swap))
            st = @ccall gc_safe = true $fp(
                Ref(ds[1])::Ref{_Vec}, Ref(ds[2])::Ref{_Vec}
            )::Cint
            _check_status(st, "swap")
            return (args[1], args[2])
        elseif op === :rot!
            c = _conv(R, args[3])
            s = _conv(T, args[4])
            (c === nothing || s === nothing) && return _NOZIG
            fp = _kp(T, Val(:rot))
            st = @ccall gc_safe = true $fp(
                Ref(ds[1])::Ref{_Vec}, Ref(ds[2])::Ref{_Vec}, Ref(c)::Ref{R}, Ref(s)::Ref{T}
            )::Cint
            _check_status(st, "rot")
            return (args[1], args[2])
        elseif op === :axpy!
            a = _conv(T, args[1])
            a === nothing && return _NOZIG
            fp = _kp(T, Val(:axpy))
            st = @ccall gc_safe = true $fp(
                Ref(a)::Ref{T}, Ref(ds[1])::Ref{_Vec}, Ref(ds[2])::Ref{_Vec}
            )::Cint
            _check_status(st, "axpy")
            return args[3]
        elseif op === :axpby!
            a = _conv(T, args[1])
            b = _conv(T, args[3])
            (a === nothing || b === nothing) && return _NOZIG
            fp = _kp(T, Val(:axpby))
            st = @ccall gc_safe = true $fp(
                Ref(a)::Ref{T}, Ref(ds[1])::Ref{_Vec}, Ref(b)::Ref{T}, Ref(ds[2])::Ref{_Vec}
            )::Cint
            _check_status(st, "axpby")
            return args[4]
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
        return y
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
        return y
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
        return x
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
        return A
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
        _check_status(st, string(kind))
        return A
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
