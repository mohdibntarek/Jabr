# Zig vectors: `n` elements of a `Memory` spaced `inc` apart, the vector
# counterpart of the Zig layout matrices. Included inside `module Zig`.

"""
    Zig.LayoutVector{T} <: AbstractVector{T}

Vector on the Zig kernels (exported as `ZigVector`): `len` elements of
`mem::Memory{T}` from element `offset + 1`, spaced `inc ≥ 1` apart.
Construct with

    Zig.LayoutVector(x::Vector)            # wrap x (no copy)
    Zig.LayoutVector(x::AbstractVector)    # copy
    Zig.LayoutVector{T}(undef, n)

Rows and columns of Zig matrices (`view(A, :, j)`, `view(A, i, :)`, `A[:, j]`)
and products such as `A * x` are Zig vectors too. Zig functions take only
Zig matrices and vectors: convert plain arrays explicitly. Constructing one
with an element type the loaded `libjabr` lacks throws `ArgumentError`.
"""
struct LayoutVector{T} <: AbstractVector{T}
    mem::Memory{T}
    offset::Int
    len::Int
    inc::Int

    function LayoutVector{T}(mem::Memory{T}, offset::Int, len::Int, inc::Int) where {T}
        _check_eltype(T)
        return LayoutVector{T}(Jabr._SkipEltypeCheck(), mem, offset, len, inc)
    end
    function LayoutVector{T}(
        ::Jabr._SkipEltypeCheck, mem::Memory{T}, offset::Int, len::Int, inc::Int
    ) where {T}
        len >= 0 || throw(ArgumentError("Zig.LayoutVector: negative length $len"))
        inc >= 1 ||
            throw(ArgumentError("Zig.LayoutVector: increment must be ≥ 1, got $inc"))
        offset >= 0 || throw(ArgumentError("Zig.LayoutVector: negative offset $offset"))
        len == 0 ||
            offset + (len - 1) * inc + 1 <= length(mem) ||
            throw(
                DimensionMismatch(
                    "Zig.LayoutVector: $len elements spaced $inc from offset $offset do not fit in $(length(mem)) stored elements",
                ),
            )
        return new{T}(mem, offset, len, inc)
    end
end

function LayoutVector{T}(::UndefInitializer, n::Integer) where {T}
    len = Int(n)
    return LayoutVector{T}(Memory{T}(undef, max(len, 0)), 0, len, 1)
end
function LayoutVector{T}(x::AbstractVector) where {T}
    if x isa Vector{T}
        mem, off = Jabr._mem_offset(x)
        return LayoutVector{T}(mem, off, length(x), 1)
    end
    v = LayoutVector{T}(undef, length(x))
    copyto!(v, x)
    return v
end
LayoutVector(x::AbstractVector{T}) where {T} = LayoutVector{T}(x)

Base.size(v::LayoutVector) = (v.len,)
Base.IndexStyle(::Type{<:LayoutVector}) = IndexLinear()
@inline function Base.getindex(v::LayoutVector, i::Int)
    @boundscheck checkbounds(v, i)
    return @inbounds v.mem[v.offset + 1 + (i - 1) * v.inc]
end
@inline function Base.setindex!(v::LayoutVector, x, i::Int)
    @boundscheck checkbounds(v, i)
    @inbounds v.mem[v.offset + 1 + (i - 1) * v.inc] = x
    return v
end
Base.strides(v::LayoutVector) = (v.inc,)
Base.stride(v::LayoutVector, d::Integer) = d == 1 ? v.inc : v.len * v.inc
Base.dataids(v::LayoutVector) = Base.dataids(v.mem)
Base.elsize(::Type{<:LayoutVector{T}}) where {T} = Base.elsize(Memory{T})
function Base.pointer(v::LayoutVector{T}) where {T}
    isempty(v.mem) && return Ptr{T}(C_NULL)
    return pointer(v.mem) + v.offset * Base.elsize(Memory{T})
end
Base.unsafe_convert(::Type{Ptr{T}}, v::LayoutVector{T}) where {T} = pointer(v)
Base.cconvert(::Type{Ptr{T}}, v::LayoutVector{T}) where {T} = v

# New arrays stay Zig for Zig element types (a type the library lacks throws
# at construction); other element types (`Bool` from `map`, ...) can only be
# plain arrays.
function Base.similar(::LayoutVector, ::Type{S}, dims::Tuple{Int}) where {S}
    return _supported(S) ? LayoutVector{S}(undef, dims[1]) : Vector{S}(undef, dims)
end
function Base.similar(::LayoutVector, ::Type{S}, dims::Tuple{Int,Int}) where {S}
    return _supported(S) ? ColMajorMatrix{S}(undef, dims...) : Matrix{S}(undef, dims)
end
# Same element type as the source: concrete, and like the source (which may
# predate the library, see `Jabr._SkipEltypeCheck`).
function Base.similar(::LayoutVector{T}, ::Type{T}, dims::Tuple{Int}) where {T}
    return _new_vector(T, dims[1])
end
function _new_vector(::Type{T}, n::Int) where {T}
    return LayoutVector{T}(Jabr._SkipEltypeCheck(), Memory{T}(undef, max(n, 0)), 0, n, 1)
end
Base.copy(v::LayoutVector{T}) where {T} = copyto!(_new_vector(T, v.len), v)
Base.Vector(v::LayoutVector{T}) where {T} = copyto!(Vector{T}(undef, v.len), v)
Base.Array(v::LayoutVector) = Vector(v)

# Rows and columns of Zig matrices are Zig vectors (no copy).
function Base.view(
    A::LayoutMatrix{T,L}, I::Union{Colon,AbstractUnitRange{<:Integer}}, j::Integer
) where {T,L}
    rows = I isa Colon ? axes(A, 1) : I
    @boundscheck checkbounds(A, rows, j)
    n = length(rows)
    off = n == 0 ? A.offset : A.offset + Jabr._linear(L, A.ld, Int(first(rows)), Int(j)) - 1
    inc = L === ColMajor ? 1 : max(A.ld, 1)
    return LayoutVector{T}(Jabr._SkipEltypeCheck(), A.mem, off, n, inc)
end
function Base.view(
    A::LayoutMatrix{T,L}, i::Integer, J::Union{Colon,AbstractUnitRange{<:Integer}}
) where {T,L}
    cols = J isa Colon ? axes(A, 2) : J
    @boundscheck checkbounds(A, i, cols)
    n = length(cols)
    off = n == 0 ? A.offset : A.offset + Jabr._linear(L, A.ld, Int(i), Int(first(cols))) - 1
    inc = L === RowMajor ? 1 : max(A.ld, 1)
    return LayoutVector{T}(Jabr._SkipEltypeCheck(), A.mem, off, n, inc)
end
# `A[:, j]` and friends copy into a new Zig vector.
function Base.similar(::LayoutMatrix, ::Type{S}, dims::Tuple{Int}) where {S}
    return _supported(S) ? LayoutVector{S}(undef, dims[1]) : Vector{S}(undef, dims)
end
function Base.similar(::LayoutMatrix{T}, ::Type{T}, dims::Tuple{Int}) where {T}
    return _new_vector(T, dims[1])
end

# A Zig vector as an `n × 1` Zig matrix on the same memory (row-major, rows
# `inc` apart), for the matrix kernels.
function _as_matrix(v::LayoutVector{T}) where {T}
    return RowMajorMatrix{T}(Jabr._SkipEltypeCheck(), v.mem, v.offset, v.len, 1, v.inc)
end

# Broadcasting over Zig arrays gives Zig arrays (`A .+ 1`, `A + B`, ...);
# element types the library cannot hold (`Bool` from comparisons, ...) give
# plain arrays, as with `similar`.
struct _ZigStyle{N} <: Broadcast.AbstractArrayStyle{N} end
_ZigStyle{N}(::Val{M}) where {N,M} = _ZigStyle{M}()
Base.BroadcastStyle(::Type{<:LayoutMatrix}) = _ZigStyle{2}()
Base.BroadcastStyle(::Type{<:LayoutVector}) = _ZigStyle{1}()
function Base.similar(bc::Broadcast.Broadcasted{_ZigStyle{N}}, ::Type{S}) where {N,S}
    ax = axes(bc)
    if _supported(S)
        length(ax) == 1 && return LayoutVector{S}(undef, length(ax[1]))
        length(ax) == 2 && return ColMajorMatrix{S}(undef, length(ax[1]), length(ax[2]))
    end
    return similar(Array{S}, ax)
end

# `reshape(v, m, k)` stays a Zig matrix on the same memory when it can (one
# column of any increment; several columns of a contiguous vector), so
# vector-times-matrix products (`v * B` reshapes `v`) run on Zig.
function Base.reshape(v::LayoutVector{T}, dims::Tuple{Int,Int}) where {T}
    m, k = dims
    m >= 0 && k >= 0 && m * k == v.len || throw(
        DimensionMismatch("cannot reshape a Zig vector of length $(v.len) to $m × $k")
    )
    k == 1 && return _as_matrix(v)
    if v.inc == 1 || m * k <= 1
        return ColMajorMatrix{T}(Jabr._SkipEltypeCheck(), v.mem, v.offset, m, k, max(m, 1))
    end
    return Base.ReshapedArray(v, dims, ())
end
