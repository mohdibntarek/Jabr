# Packed symmetric, Hermitian and triangular matrices: one triangle of an
# `n × n` matrix stored contiguously in a `Memory` (n(n+1)/2 elements).
#
# Like the dense layout matrices they come in two families with identical
# storage, `Jabr.Julia.Packed*` (pure-Julia kernels) and `Jabr.Zig.Packed*`
# (Zig kernels), so converting between them is zero-copy. The layout
# parameter `L` picks the packing order: `ColMajor` packs column by column
# (the BLAS/LAPACK `xSPMV` order), `RowMajor` row by row. A row-packed
# triangle is exactly the column-packed opposite triangle of the transpose,
# which makes `transpose` zero-copy and lets one set of kernels serve both.
#
# This file defines the abstract types and the per-family struct template;
# the operations live in `packed_ops.jl`.

"""
    AbstractPackedMatrix{T,L} <: AbstractMatrix{T}

Supertype of the packed matrices ([`PackedSymmetric`](@ref),
[`PackedHermitian`](@ref), [`PackedTriangular`](@ref) of either family).
Fields: `mem::Memory{T}`, `offset::Int` (0-based start), `n::Int`,
`upper::Bool` (the stored triangle) and, for triangular matrices,
`unit::Bool` (implicit unit diagonal).
"""
abstract type AbstractPackedMatrix{T,L<:MemoryLayout} <: AbstractMatrix{T} end
"Packed symmetric matrices of either family."
abstract type AbstractPackedSymmetric{T,L} <: AbstractPackedMatrix{T,L} end
"Packed Hermitian matrices of either family."
abstract type AbstractPackedHermitian{T,L} <: AbstractPackedMatrix{T,L} end
"Packed triangular matrices of either family."
abstract type AbstractPackedTriangular{T,L} <: AbstractPackedMatrix{T,L} end

"""
    packedlength(n) = n * (n + 1) ÷ 2

Number of stored elements of a packed `n × n` triangle.
"""
packedlength(n::Integer) = (Int(n) * (Int(n) + 1)) >> 1

function _packed_check(mem::Memory, offset::Int, n::Int, name)
    n >= 0 || throw(ArgumentError("$name: n must be non-negative, got $n"))
    (offset >= 0 && offset + packedlength(n) <= length(mem)) || throw(
        DimensionMismatch(
            "$name: storage of length $(length(mem)) with offset $offset cannot hold a packed $(n)×$(n) triangle ($(packedlength(n)) elements)",
        ),
    )
    return nothing
end

# (Memory, 0-based offset) of a vector that owns or views contiguous memory.
_vec_mem(v::Memory) = (v, 0)
_vec_mem(v::Vector) = (v.ref.mem, Base.memoryrefoffset(v.ref) - 1)
function _vec_mem(v::SubArray{<:Any,1,<:Union{Memory,Vector},<:Tuple{AbstractUnitRange}})
    m, o = _vec_mem(parent(v))
    return (m, o + first(parentindices(v)[1]) - 1)
end
function _vec_mem(v::AbstractVector)
    return throw(
        ArgumentError(
            "packed storage must be a Vector, Memory or a contiguous view of one (got $(typeof(v))); copy it first",
        ),
    )
end

function _packed_defs(fam::String)
    J = Jabr
    defs = Expr(:block)
    for (name, abs, tri) in (
        ("PackedSymmetric", :AbstractPackedSymmetric, false),
        ("PackedHermitian", :AbstractPackedHermitian, false),
        ("PackedTriangular", :AbstractPackedTriangular, true),
    )
        S = Symbol(name)
        full = "$fam.$name"
        fields = if tri
            :(mem::Memory{T}; offset::Int; n::Int; upper::Bool; unit::Bool)
        else
            :(mem::Memory{T}; offset::Int; n::Int; upper::Bool)
        end
        args = tri ? (:mem, :offset, :n, :upper, :unit) : (:mem, :offset, :n, :upper)
        sig = if tri
            :(mem::Memory{T}, offset::Int, n::Int, upper::Bool, unit::Bool)
        else
            :(mem::Memory{T}, offset::Int, n::Int, upper::Bool)
        end
        unitkw = tri ? (Expr(:kw, :(unit::Bool), false),) : ()
        unitarg = tri ? (:unit,) : ()
        punit = tri ? (:(P.unit),) : ()
        push!(
            defs.args,
            quote
                struct $S{T,L<:$J.MemoryLayout} <: $J.$abs{T,L}
                    $(fields.args...)
                    function $S{T,L}($(sig.args...)) where {T,L<:$J.MemoryLayout}
                        _check_eltype(T)
                        return $S{T,L}($J._SkipEltypeCheck(), $(args...))
                    end
                    function $S{T,L}(
                        ::$J._SkipEltypeCheck, $(sig.args...)
                    ) where {T,L<:$J.MemoryLayout}
                        $J._packed_check(mem, offset, n, $full)
                        return new{T,L}($(args...))
                    end
                end
                # Storage of `P` itself (or a copy): no element-type check,
                # like `_rewrap`.
                $J._pk_wrap(
                    ::$S{T},
                    ::Type{L},
                    mem::Memory{T},
                    offset::Int,
                    n::Int,
                    upper::Bool,
                    unit::Bool,
                ) where {T,L} =
                    $S{T,L}($J._SkipEltypeCheck(), mem, offset, n, upper, $(unitarg...))
                $J._pk_family(::$S) = $(QuoteNode(Symbol(fam)))
                $J._pk_proto(::$S{T}) where {T} = LayoutMatrix{T,$J.ColMajor}(
                    $J._SkipEltypeCheck(), Memory{T}(undef, 0), 0, 0, 0, 1
                )

                # Uninitialized storage.
                $S{T}(
                    ::UndefInitializer,
                    n::Integer;
                    uplo=:U,
                    layout::Type{<:$J.MemoryLayout}=$J.ColMajor,
                    $(unitkw...),
                ) where {T} = $S{T,layout}(
                    Memory{T}(undef, $J.packedlength(n)),
                    0,
                    Int(n),
                    $J._parse_uplo(uplo) === :U,
                    $(unitarg...),
                )
                # Pack triangle `uplo` of a square matrix (copies).
                function $S(
                    A::AbstractMatrix{T};
                    uplo=:U,
                    layout::Type{<:$J.MemoryLayout}=$J.ColMajor,
                    $(unitkw...),
                ) where {T}
                    n = $J._checksquare_pk(A)
                    P = $S{T}(undef, n; uplo=uplo, layout=layout, $(unitarg...))
                    return $J._pack!(P, A)
                end
                # Zero-copy view of existing packed data.
                function $S(
                    data::AbstractVector{T},
                    n::Integer;
                    uplo=:U,
                    layout::Type{<:$J.MemoryLayout}=$J.ColMajor,
                    $(unitkw...),
                ) where {T}
                    mem, off = $J._vec_mem(data)
                    length(data) >= $J.packedlength(n) || throw(
                        DimensionMismatch(
                            "packed data has length $(length(data)); need $($J.packedlength(n))",
                        ),
                    )
                    return $S{T,layout}(
                        mem, off, Int(n), $J._parse_uplo(uplo) === :U, $(unitarg...)
                    )
                end
                # Zero-copy conversion from the same structure of either family.
                $S(P::$J.$abs{T,L}) where {T,L} =
                    $S{T,L}(P.mem, P.offset, P.n, P.upper, $(punit...))
            end,
        )
    end
    return defs
end

function _pk_wrap end
function _pk_family end
function _pk_proto end
