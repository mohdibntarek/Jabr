# `Jabr.Julia`: layout matrices that run the pure-Julia `JuliaBlas3` kernels.

"""
    Jabr.Julia

Layout matrices backed by the pure-Julia kernels: [`Julia.LayoutMatrix`](@ref),
with the aliases `Julia.RowMajorMatrix` and `Julia.ColMajorMatrix` (also
exported from `Jabr` as `RowMajorMatrix`/`ColMajorMatrix`). Any element type
works; `Float32`/`Float64` and their complex types use the packed SIMD path,
everything else the generic scalar path.
"""
module Julia

using ..Jabr: Jabr, AbstractLayoutMatrix, MemoryLayout, RowMajor, ColMajor

"""
    Julia.LayoutMatrix{T,L} <: AbstractLayoutMatrix{T,L}

Matrix stored in `mem::Memory{T}` from element `offset + 1` with layout `L`
and leading dimension `ld`; kernel calls run the Julia kernels. Construct with

    Julia.RowMajorMatrix(data, rows, cols; ld=cols)   # wrap a flat buffer (no copy)
    Julia.ColMajorMatrix(data, rows, cols; ld=rows)
    Julia.ColMajorMatrix(A)                           # share A if possible, else copy
    Julia.RowMajorMatrix{T}(undef, rows, cols)

`Julia.RowMajorMatrix(Z)` for a `Zig.RowMajorMatrix` `Z` (and the column-major
analogue) shares `Z`'s memory, switching the backend without copying.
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
        Jabr._layout_check(
            L,
            mem,
            offset,
            rows,
            cols,
            ld,
            L === RowMajor ? "Julia.RowMajorMatrix" : "Julia.ColMajorMatrix",
        )
        return new{T,L}(mem, offset, rows, cols, ld)
    end
end

_check_eltype(::Type) = nothing
_supported(::Type) = true
LayoutMatrix{T,L}(::Jabr._SkipEltypeCheck, args...) where {T,L} = LayoutMatrix{T,L}(args...)

Core.eval(@__MODULE__, Jabr._family_defs("Julia"))
Core.eval(@__MODULE__, Jabr._packed_defs("Julia"))

@doc """
    Julia.RowMajorMatrix{T} = Julia.LayoutMatrix{T,RowMajor}

Row-major matrix on the Julia kernels. See [`Julia.LayoutMatrix`](@ref).
""" RowMajorMatrix

@doc """
    Julia.ColMajorMatrix{T} = Julia.LayoutMatrix{T,ColMajor}

Column-major matrix on the Julia kernels. See [`Julia.LayoutMatrix`](@ref).
""" ColMajorMatrix

end # module Julia

# Unchecked construction for the hot sugar path (arguments derived from a
# valid array, so the constructor's checks would be redundant).
@inline _jl_unsafe(
    ::Type{L}, mem::Memory{T}, off::Int, r::Int, c::Int, ld::Int
) where {T,L} = Julia.LayoutMatrix{T,L}(mem, off, r, c, ld)

# ---------------------------------------------------------------------------
# Julia-kernel backend: flag-level operations on any layout matrix
# ---------------------------------------------------------------------------

const _JWS = JuliaBlas3.Workspace

# Flat 1-based storage span for the row-major-frame cores.
@inline function _buf(X::AbstractLayoutMatrix{T,L}) where {T,L}
    n = _layout_storage_len(_outer(L, X.rows, X.cols), X.ld, _inner(L, X.rows, X.cols))
    return view(X.mem, (X.offset + 1):(X.offset + n))
end

_ws_threads(ws::_JWS, threads::Integer) = JuliaBlas3._resolve_threads(ws, threads)

function _lgemm!(
    ws::_JWS{T},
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
    m, n = size(C)
    k = _op_dims(A, atr)[2]
    if _iscol(C)
        # Row-major storage of C is Cᵀ = op(B)ᵀ * op(A)ᵀ.
        sb, cb = _sflags(B, !btr, bcj)
        sa, ca = _sflags(A, !atr, acj)
        JuliaBlas3._gemm_core!(
            ws,
            _buf(C),
            C.ld,
            _buf(B),
            B.ld,
            sb,
            cb,
            _buf(A),
            A.ld,
            sa,
            ca,
            n,
            m,
            k,
            a,
            b,
            nt,
        )
    else
        sa, ca = _sflags(A, atr, acj)
        sb, cb = _sflags(B, btr, bcj)
        JuliaBlas3._gemm_core!(
            ws,
            _buf(C),
            C.ld,
            _buf(A),
            A.ld,
            sa,
            ca,
            _buf(B),
            B.ld,
            sb,
            cb,
            m,
            n,
            k,
            a,
            b,
            nt,
        )
    end
    return C
end

# A column-major C is stored as Cᵀ, which equals C (symmetric) or conj(C)
# (Hermitian), and its stored triangle is swapped.
function _lrankk!(
    ws::_JWS{T},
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
    n = size(C, 1)
    k = _op_dims(A, ltr)[2]
    f = herm && _iscol(C)     # Hermitian + transposed storage: conjugate all
    up = xor(upper, _iscol(C))
    if B === nothing
        x = _sflags(A, ltr, xor(lcj, f))
        y = _sflags(A, ltr, herm ? !xor(lcj, f) : lcj)
        JuliaBlas3._rankk_core!(
            ws,
            _buf(C),
            C.ld,
            n,
            k,
            b,
            up,
            herm,
            nt,
            _buf(A),
            A.ld,
            x[1],
            x[2],
            _buf(A),
            A.ld,
            y[1],
            y[2],
            a,
        )
    else
        x1 = _sflags(A, ltr, xor(lcj, f))
        y1 = _sflags(B, rtr, herm ? !xor(rcj, f) : rcj)
        x2 = _sflags(B, rtr, xor(rcj, f))
        y2 = _sflags(A, ltr, herm ? !xor(lcj, f) : lcj)
        a1 = f ? conj(a) : a
        a2 = herm ? (f ? a : conj(a)) : a
        JuliaBlas3._rankk_core!(
            ws,
            _buf(C),
            C.ld,
            n,
            k,
            b,
            up,
            herm,
            nt,
            _buf(A),
            A.ld,
            x1[1],
            x1[2],
            _buf(B),
            B.ld,
            y1[1],
            y1[2],
            a1,
            _buf(B),
            B.ld,
            x2[1],
            x2[2],
            _buf(A),
            A.ld,
            y2[1],
            y2[2],
            a2,
        )
    end
    return C
end

# GEMMT through the one-term rank-k core: C = X*Yᵀ with X = op(A), Y = op(B)ᵀ;
# a column-major C computes its stored transpose Cᵀ = op(B)ᵀ*op(A)ᵀ.
function _lgemmt!(
    ws::_JWS{T},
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
    n = size(C, 1)
    k = _op_dims(A, atr)[2]
    up = xor(upper, _iscol(C))
    if _iscol(C)
        x = _sflags(B, !btr, bcj)
        y = _sflags(A, atr, acj)
        JuliaBlas3._rankk_core!(
            ws,
            _buf(C),
            C.ld,
            n,
            k,
            b,
            up,
            false,
            nt,
            _buf(B),
            B.ld,
            x[1],
            x[2],
            _buf(A),
            A.ld,
            y[1],
            y[2],
            a,
        )
    else
        x = _sflags(A, atr, acj)
        y = _sflags(B, !btr, bcj)
        JuliaBlas3._rankk_core!(
            ws,
            _buf(C),
            C.ld,
            n,
            k,
            b,
            up,
            false,
            nt,
            _buf(A),
            A.ld,
            x[1],
            x[2],
            _buf(B),
            B.ld,
            y[1],
            y[2],
            a,
        )
    end
    return C
end

function _lsymm!(
    ws::_JWS{T},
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
    m, n = size(C)
    # A column-major A is stored as Aᵀ: the triangle swaps, and a Hermitian
    # A reads as conj(A). A column-major C transposes the equation, which
    # swaps the side and again conjugates a Hermitian A.
    ups = xor(upper, _iscol(A))
    acj = xor(ucj, herm && xor(_iscol(A), _iscol(C)))
    if _iscol(C)
        sb, cb = _sflags(B, !btr, bcj)
        JuliaBlas3._symm_core!(
            ws,
            _buf(C),
            C.ld,
            _buf(A),
            A.ld,
            acj,
            _buf(B),
            B.ld,
            sb,
            cb,
            n,
            m,
            a,
            b,
            !side_left,
            ups,
            herm,
            nt,
        )
    else
        sb, cb = _sflags(B, btr, bcj)
        JuliaBlas3._symm_core!(
            ws,
            _buf(C),
            C.ld,
            _buf(A),
            A.ld,
            acj,
            _buf(B),
            B.ld,
            sb,
            cb,
            m,
            n,
            a,
            b,
            side_left,
            ups,
            herm,
            nt,
        )
    end
    return C
end

function _ltri!(
    ws::_JWS{T},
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
    m, n = size(X)
    ups = xor(upper, _iscol(A))
    # Column-major A is stored as Aᵀ; a column-major X transposes the equation
    # (side swaps and op(A) becomes op(A)ᵀ).
    trs = xor(xor(tr, _iscol(A)), _iscol(X))
    if _iscol(X)
        JuliaBlas3._tri_core!(
            ws,
            _buf(A),
            A.ld,
            _buf(X),
            X.ld,
            n,
            m,
            a,
            !side_left,
            ups,
            trs,
            cj,
            unit,
            nt,
            is_trmm,
        )
    else
        JuliaBlas3._tri_core!(
            ws,
            _buf(A),
            A.ld,
            _buf(X),
            X.ld,
            m,
            n,
            a,
            side_left,
            ups,
            trs,
            cj,
            unit,
            nt,
            is_trmm,
        )
    end
    return X
end

# Workspace-first layout kernels as methods of the `JuliaBlas3` functions.
Core.eval(JuliaBlas3, _ws_kernel_defs(:($(JuliaBlas3).Workspace), :($(Julia).LayoutMatrix)))
