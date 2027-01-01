# Layout-typed matrices shared by the Julia and Zig backends.
#
# An `AbstractLayoutMatrix{T,L}` is a logical `rows × cols` matrix stored in a
# Julia `Memory{T}` starting at element `offset + 1`, in row-major
# (`L = RowMajor`) or column-major (`L = ColMajor`) order with leading
# dimension `ld`. Two concrete families share this representation and differ
# only in the kernels they dispatch to:
#
#   * `Jabr.Julia.LayoutMatrix` (`Julia.RowMajorMatrix`/`Julia.ColMajorMatrix`,
#     also exported as `RowMajorMatrix`/`ColMajorMatrix`) runs the pure-Julia
#     `JuliaBlas3` kernels;
#   * `Jabr.Zig.LayoutMatrix` (`Zig.RowMajorMatrix`/`Zig.ColMajorMatrix`,
#     exported as `ZigRowMajorMatrix`/`ZigColMajorMatrix`) calls the native Zig
#     kernels through the C ABI of `libjabr`.
#
# Because both wrap the same kind of buffer, converting between the families
# (and to/from `Matrix`) is zero-copy. The layout is a type parameter, so every
# kernel call resolves the storage orientation at compile time: a column-major
# operand is the row-major storage of its transpose and a column-major result
# is computed as the transposed product (`_lgemm!` & co. below map each mix of
# layouts to one call of the flag-based cores, with no copies).

"""
    MemoryLayout

Storage order of an [`AbstractLayoutMatrix`](@ref): [`RowMajor`](@ref) or
[`ColMajor`](@ref).
"""
abstract type MemoryLayout end

"""
    RowMajor()

Row-major storage: element `(i, j)` lives at `mem[offset + (i - 1) * ld + j]`.
"""
struct RowMajor <: MemoryLayout end

"""
    ColMajor()

Column-major storage (Julia's native order): element `(i, j)` lives at
`mem[offset + (j - 1) * ld + i]`.
"""
struct ColMajor <: MemoryLayout end

@inline _flip(::Type{RowMajor}) = ColMajor
@inline _flip(::Type{ColMajor}) = RowMajor
@inline _linear(::Type{RowMajor}, ld::Int, i::Int, j::Int) = (i - 1) * ld + j
@inline _linear(::Type{ColMajor}, ld::Int, i::Int, j::Int) = (j - 1) * ld + i
# Elements per leading-dimension stride: columns (row-major) or rows (col-major).
@inline _inner(::Type{RowMajor}, rows::Int, cols::Int) = cols
@inline _inner(::Type{ColMajor}, rows::Int, cols::Int) = rows
@inline _outer(::Type{RowMajor}, rows::Int, cols::Int) = rows
@inline _outer(::Type{ColMajor}, rows::Int, cols::Int) = cols

@inline function _layout_storage_len(outer::Int, ld::Int, inner::Int)
    (outer <= 0 || inner <= 0) && return 0
    return Base.checked_add(Base.checked_mul(outer - 1, ld), inner)
end
@inline _storage_len(outer::Int, ld::Int, inner::Int) =
    _layout_storage_len(outer, ld, inner)

"""
    AbstractLayoutMatrix{T,L<:MemoryLayout} <: AbstractMatrix{T}

Supertype of the Jabr matrix families. Every subtype stores a logical
`rows × cols` matrix in `mem::Memory{T}` from element `offset + 1` in layout
`L` with leading dimension `ld` (`ld >= cols` for `RowMajor`, `ld >= rows`
for `ColMajor`). Concrete families: [`Jabr.Julia.LayoutMatrix`](@ref) (Julia
kernels) and [`Jabr.Zig.LayoutMatrix`](@ref) (Zig kernels).

`transpose(A)` (and `adjoint(A)` for real `T`) returns the same buffer in the
opposite layout, `view(A, rows, cols)` with unit ranges returns a sub-matrix
that keeps `ld`, and `unbox(A)` returns a `Matrix` (or its transpose) over the
same memory when `A` is unpadded. All of these are zero-copy.
"""
abstract type AbstractLayoutMatrix{T,L<:MemoryLayout} <: AbstractMatrix{T} end

# Family interface: `_rewrap(A, L2, mem, offset, rows, cols, ld)` builds a
# matrix of `A`'s family (no validation beyond the constructor's), and
# `_family_alloc(A, S, L2, rows, cols)` allocates a new dense one.
function _rewrap end
function _family_alloc end

function _layout_check(
    ::Type{L}, mem::Memory, offset::Int, rows::Int, cols::Int, ld::Int, name
) where {L}
    (L === RowMajor || L === ColMajor) || throw(ArgumentError("unsupported layout $L"))
    rows >= 0 && cols >= 0 || throw(ArgumentError("matrix dimensions must be non-negative"))
    offset >= 0 || throw(ArgumentError("offset must be non-negative"))
    inner = _inner(L, rows, cols)
    what = L === RowMajor ? "cols" : "rows"
    ld >= inner || throw(DimensionMismatch("ld ($ld) must be >= $what ($inner)"))
    need = _layout_storage_len(_outer(L, rows, cols), ld, inner)
    length(mem) - offset >= need || throw(
        DimensionMismatch(
            "$name buffer has $(length(mem) - offset) elements after the offset; need $need",
        ),
    )
    return nothing
end

# `(mem, offset)` of a Memory-backed contiguous vector.
_mem_offset(data::Memory) = (data, 0)
_mem_offset(data::Vector) = (data.ref.mem, Base.memoryrefoffset(data.ref) - 1)
function _mem_offset(
    data::SubArray{T,1,P,Tuple{UnitRange{Int}},true}
) where {T,P<:Union{Vector{T},Memory{T}}}
    mem, off = _mem_offset(parent(data))
    return (mem, off + first(parentindices(data)[1]) - 1)
end
function _mem_offset(data::AbstractVector)
    return throw(
        ArgumentError(
            "layout matrices wrap Memory-backed storage (Memory, Vector, or a contiguous view of one); got $(typeof(data)). Use collect(data).",
        ),
    )
end

"""
    layout(A::AbstractLayoutMatrix) -> RowMajor() or ColMajor()
"""
layout(::AbstractLayoutMatrix{T,L}) where {T,L} = L()

Base.size(A::AbstractLayoutMatrix) = (A.rows, A.cols)
Base.IndexStyle(::Type{<:AbstractLayoutMatrix}) = IndexCartesian()
Base.strides(A::AbstractLayoutMatrix{T,RowMajor}) where {T} = (A.ld, 1)
Base.strides(A::AbstractLayoutMatrix{T,ColMajor}) where {T} = (1, A.ld)
function Base.stride(A::AbstractLayoutMatrix, d::Integer)
    if d == 1
        strides(A)[1]
    elseif d == 2
        strides(A)[2]
    else
        throw(ArgumentError("dimension out of range"))
    end
end
Base.dataids(A::AbstractLayoutMatrix) = Base.dataids(A.mem)
Base.elsize(::Type{<:AbstractLayoutMatrix{T}}) where {T} = Base.elsize(Memory{T})

# Raw pointer to element (1, 1) (valid while `A.mem` is rooted).
function Base.pointer(A::AbstractLayoutMatrix{T}) where {T}
    isempty(A.mem) && return Ptr{T}(C_NULL)
    return pointer(A.mem) + A.offset * Base.elsize(Memory{T})
end
Base.unsafe_convert(::Type{Ptr{T}}, A::AbstractLayoutMatrix{T}) where {T} = pointer(A)
Base.cconvert(::Type{Ptr{T}}, A::AbstractLayoutMatrix{T}) where {T} = A

"""
    storage(A::AbstractLayoutMatrix) -> SubArray

The flat span of `A.mem` holding `A` (a contiguous view, zero-copy).
"""
function storage(A::AbstractLayoutMatrix{T,L}) where {T,L}
    return view(
        A.mem,
        (A.offset + 1):(A.offset + _layout_storage_len(
            _outer(L, A.rows, A.cols), A.ld, _inner(L, A.rows, A.cols)
        )),
    )
end
# `parent` is the flat storage span (the buffer a flat-buffer kernel takes).
Base.parent(A::AbstractLayoutMatrix) = storage(A)

@inline function Base.getindex(A::AbstractLayoutMatrix{T,L}, i::Int, j::Int) where {T,L}
    @boundscheck checkbounds(A, i, j)
    return @inbounds A.mem[A.offset + _linear(L, A.ld, i, j)]
end
@inline function Base.setindex!(A::AbstractLayoutMatrix{T,L}, v, i::Int, j::Int) where {T,L}
    @boundscheck checkbounds(A, i, j)
    @inbounds A.mem[A.offset + _linear(L, A.ld, i, j)] = v
    return A
end

# New dense matrices keep the family (and, for 2-D shapes, the layout).
function Base.similar(A::AbstractLayoutMatrix, ::Type{S}, dims::Tuple{Int,Int}) where {S}
    return _family_alloc(A, S, _layout_type(A), dims[1], dims[2])
end
function Base.similar(A::AbstractLayoutMatrix, ::Type{S}, dims::Tuple{Int}) where {S}
    return Vector{S}(undef, dims)
end
function Base.similar(
    A::AbstractLayoutMatrix, ::Type{S}, dims::Tuple{Int,Int,Int,Vararg{Int}}
) where {S}
    return Array{S}(undef, dims)
end
@inline _layout_type(::AbstractLayoutMatrix{T,L}) where {T,L} = L

function Base.copy(A::AbstractLayoutMatrix{T,L}) where {T,L}
    B = _family_alloc(A, T, L, A.rows, A.cols)
    @inbounds for j in 1:A.cols, i in 1:A.rows
        B[i, j] = A[i, j]
    end
    return B
end
function Base.Matrix(A::AbstractLayoutMatrix{T}) where {T}
    M = Matrix{T}(undef, A.rows, A.cols)
    @inbounds for j in 1:A.cols, i in 1:A.rows
        M[i, j] = A[i, j]
    end
    return M
end
Base.Array(A::AbstractLayoutMatrix) = Matrix(A)

# Zero-copy transpose: the same buffer read in the opposite layout. Restricted
# to numbers, whose transpose is the identity elementwise.
function Base.transpose(A::AbstractLayoutMatrix{T,L}) where {T<:Number,L}
    return _rewrap(A, _flip(L), A.mem, A.offset, A.cols, A.rows, A.ld)
end

# Zero-copy sub-matrix that keeps the parent's leading dimension.
function Base.view(
    A::AbstractLayoutMatrix{T,L},
    I::AbstractUnitRange{<:Integer},
    J::AbstractUnitRange{<:Integer},
) where {T,L}
    @boundscheck checkbounds(A, I, J)
    r, c = length(I), length(J)
    (r == 0 || c == 0) &&
        return _rewrap(A, L, A.mem, A.offset, r, c, max(A.ld, _inner(L, r, c)))
    off = A.offset + _linear(L, A.ld, Int(first(I)), Int(first(J))) - 1
    return _rewrap(A, L, A.mem, off, r, c, A.ld)
end
function Base.view(A::AbstractLayoutMatrix, ::Colon, J::AbstractUnitRange{<:Integer})
    return view(A, axes(A, 1), J)
end
function Base.view(A::AbstractLayoutMatrix, I::AbstractUnitRange{<:Integer}, ::Colon)
    return view(A, I, axes(A, 2))
end
Base.view(A::AbstractLayoutMatrix, ::Colon, ::Colon) = A

# ---------------------------------------------------------------------------
# Layout -> row-major storage flags (all compile-time constants)
# ---------------------------------------------------------------------------

@inline _iscol(::AbstractLayoutMatrix{T,RowMajor}) where {T} = false
@inline _iscol(::AbstractLayoutMatrix{T,ColMajor}) where {T} = true

# Storage (row-major frame) flags of the logical operand op(X), where op has
# transpose/conjugate flags (tr, cj): a column-major X is stored as Xᵀ.
@inline _sflags(X::AbstractLayoutMatrix, tr::Bool, cj::Bool) = (xor(tr, _iscol(X)), cj)

@inline _op_dims(X::AbstractMatrix, tr::Bool) =
    tr ? (size(X, 2), size(X, 1)) : (size(X, 1), size(X, 2))

@inline function _side_flag(side::Char)
    side == 'L' ||
        side == 'l' ||
        side == 'R' ||
        side == 'r' ||
        throw(ArgumentError("side must be 'L' or 'R'"))
    return side == 'L' || side == 'l'
end
@inline function _uplo_flag(uplo::Char)
    uplo == 'L' ||
        uplo == 'l' ||
        uplo == 'U' ||
        uplo == 'u' ||
        throw(ArgumentError("uplo must be 'L' or 'U'"))
    return uplo == 'U' || uplo == 'u'
end
@inline function _diag_flag(diag::Char)
    diag == 'N' ||
        diag == 'n' ||
        diag == 'U' ||
        diag == 'u' ||
        throw(ArgumentError("diag must be 'N' or 'U'"))
    return diag == 'U' || diag == 'u'
end

# ---------------------------------------------------------------------------
# Backend-generic flag-level operations
# ---------------------------------------------------------------------------
#
# Each backend adds methods keyed on its workspace type:
#   _lgemm!(ws, C, A, atr, acj, B, btr, bcj, a, b, nt)
#       C = a * op(A) * op(B) + b * C
#   _lrankk!(ws, C, upper, herm, A, ltr, lcj, B_or_nothing, rtr, rcj, a, b, nt)
#       symmetric: C = a*L*Lᵀ (+ a*R*Lᵀ ...) / Hermitian: a*L*Lᴴ, a*L*Rᴴ + conj(a)*R*Lᴴ
#       on triangle `upper` (logical, in C's own layout), L = op(A), R = op(B)
#   _lsymm!(ws, C, A, ucj, B, btr, bcj, a, b, side_left, upper, herm, nt)
#       C = a*S*op(B) + b*C (left) or a*op(B)*S + b*C, S from triangle `upper` of A
#   _ltri!(ws, A, X, a, side_left, upper, tr, cj, unit, nt, is_trmm)
#       X = a*op(A)*X / a*X*op(A), or the in-place triangular solve
#   _lgemmt!(ws, C, upper, A, atr, acj, B, btr, bcj, a, b, nt)
#       triangle `upper` of C = a * op(A) * op(B) + b * C (GEMMT)
# and `_ws_threads(ws, threads)` (validated thread count for `nt`).
function _lgemm! end
function _lgemmt! end
function _lrankk! end
function _lsymm! end
function _ltri! end
function _ws_threads end

# ---------------------------------------------------------------------------
# Workspace-first BLAS-style kernels on layout matrices (any backend)
# ---------------------------------------------------------------------------

@inline function _trans_bools(t::Char)
    c = JuliaBlas3._trans_code(t)
    return (c != 0, c == 2)
end

function _k_gemm!(
    ws,
    C::AbstractLayoutMatrix{T},
    A::AbstractLayoutMatrix{T},
    B::AbstractLayoutMatrix{T},
    alpha,
    beta,
    transa::Char,
    transb::Char,
    threads::Integer,
) where {T}
    atr, acj = _trans_bools(transa)
    btr, bcj = _trans_bools(transb)
    m, n = size(C)
    ma, ka = _op_dims(A, atr)
    kb, nb = _op_dims(B, btr)
    (ma == m && kb == ka && nb == n) || throw(
        DimensionMismatch(
            "gemm!: C is $(m)×$(n), op(A) is $(ma)×$(ka), op(B) is $(kb)×$(nb)"
        ),
    )
    nt = _ws_threads(ws, threads)
    return _lgemm!(ws, C, A, atr, acj, B, btr, bcj, T(alpha), T(beta), nt)
end

function _rankk_dims(name, C::AbstractMatrix, A::AbstractMatrix, tr::Bool)
    n1, n2 = size(C)
    n1 == n2 || throw(DimensionMismatch("$name: C must be square, got $(n1)×$(n2)"))
    na, k = _op_dims(A, tr)
    na == n1 || throw(DimensionMismatch("$name: op(A) is $(na)×$(k); C is $(n1)×$(n2)"))
    return n1, k
end

# Rank-k `trans` for symmetric updates: real 'C' is 'T'; complex 'C' rejected.
function _sym_trans(::Type{T}, trans::Char, name) where {T}
    c = JuliaBlas3._trans_code(trans)
    c == 2 && !(T <: Complex) && (c = 1)
    c == 2 && throw(ArgumentError("$name trans must be 'N' or 'T' for complex scalars"))
    return c == 1
end
# Rank-k `trans` for Hermitian updates: 'N' or 'C' ('T' rejected for complex).
function _herm_trans(::Type{T}, trans::Char, name) where {T}
    c = JuliaBlas3._trans_code(trans)
    (T <: Complex && c == 1) &&
        throw(ArgumentError("$name trans must be 'N' or 'C' for complex scalars"))
    return c != 0
end

function _k_syrk!(
    ws,
    C::AbstractLayoutMatrix{T},
    A::AbstractLayoutMatrix{T},
    alpha,
    beta,
    uplo::Char,
    trans::Char,
    threads::Integer,
) where {T}
    tr = _sym_trans(T, trans, "SYRK")
    upper = _uplo_flag(uplo)
    _rankk_dims("syrk!", C, A, tr)
    nt = _ws_threads(ws, threads)
    return _lrankk!(
        ws, C, upper, false, A, tr, false, nothing, false, false, T(alpha), T(beta), nt
    )
end

function _k_syr2k!(
    ws,
    C::AbstractLayoutMatrix{T},
    A::AbstractLayoutMatrix{T},
    B::AbstractLayoutMatrix{T},
    alpha,
    beta,
    uplo::Char,
    trans::Char,
    threads::Integer,
) where {T}
    tr = _sym_trans(T, trans, "SYR2K")
    upper = _uplo_flag(uplo)
    _rankk_dims("syr2k!", C, A, tr)
    size(B) == size(A) || throw(
        DimensionMismatch("syr2k!: A is $(size(A)), B is $(size(B)); sizes must match")
    )
    nt = _ws_threads(ws, threads)
    return _lrankk!(ws, C, upper, false, A, tr, false, B, tr, false, T(alpha), T(beta), nt)
end

function _k_herk!(
    ws,
    C::AbstractLayoutMatrix{T},
    A::AbstractLayoutMatrix{T},
    alpha,
    beta,
    uplo::Char,
    trans::Char,
    threads::Integer,
) where {T}
    tr = _herm_trans(T, trans, "HERK")
    upper = _uplo_flag(uplo)
    n, k = _rankk_dims("herk!", C, A, tr)
    (isreal(alpha) && isreal(beta)) ||
        throw(ArgumentError("HERK alpha and beta must be real"))
    a = T(convert(real(T), real(alpha)))
    b = T(convert(real(T), real(beta)))
    nt = _ws_threads(ws, threads)
    n == 0 && return C
    (k == 0 || iszero(a)) && isone(b) && return C
    return _lrankk!(ws, C, upper, true, A, tr, tr, nothing, false, false, a, b, nt)
end

function _k_her2k!(
    ws,
    C::AbstractLayoutMatrix{T},
    A::AbstractLayoutMatrix{T},
    B::AbstractLayoutMatrix{T},
    alpha,
    beta,
    uplo::Char,
    trans::Char,
    threads::Integer,
) where {T}
    tr = _herm_trans(T, trans, "HER2K")
    upper = _uplo_flag(uplo)
    n, k = _rankk_dims("her2k!", C, A, tr)
    size(B) == size(A) || throw(
        DimensionMismatch("her2k!: A is $(size(A)), B is $(size(B)); sizes must match")
    )
    isreal(beta) || throw(ArgumentError("HER2K beta must be real"))
    a = T(alpha)
    b = T(convert(real(T), real(beta)))
    nt = _ws_threads(ws, threads)
    n == 0 && return C
    (k == 0 || iszero(a)) && isone(b) && return C
    return _lrankk!(ws, C, upper, true, A, tr, tr, B, tr, tr, a, b, nt)
end

function _symm_check(
    name, C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, side_left::Bool
)
    m, n = size(C)
    size(B) == (m, n) ||
        throw(DimensionMismatch("$name: B must be $(m)×$(n), got $(size(B))"))
    ad = side_left ? m : n
    size(A) == (ad, ad) ||
        throw(DimensionMismatch("$name: A must be $(ad)×$(ad), got $(size(A))"))
    return nothing
end

function _k_symm!(
    ws,
    herm::Bool,
    C::AbstractLayoutMatrix{T},
    A::AbstractLayoutMatrix{T},
    B::AbstractLayoutMatrix{T},
    alpha,
    beta,
    side::Char,
    uplo::Char,
    threads::Integer,
) where {T}
    side_left = _side_flag(side)
    upper = _uplo_flag(uplo)
    _symm_check(herm ? "hemm!" : "symm!", C, A, B, side_left)
    nt = _ws_threads(ws, threads)
    return _lsymm!(
        ws, C, A, false, B, false, false, T(alpha), T(beta), side_left, upper, herm, nt
    )
end

function _tri_check(name, A::AbstractMatrix, X::AbstractMatrix, side_left::Bool)
    m, n = size(X)
    ad = side_left ? m : n
    size(A) == (ad, ad) ||
        throw(DimensionMismatch("$name: A must be $(ad)×$(ad), got $(size(A))"))
    return nothing
end

function _k_tri!(
    ws,
    is_trmm::Bool,
    A::AbstractLayoutMatrix{T},
    B::AbstractLayoutMatrix{T},
    alpha,
    side::Char,
    uplo::Char,
    transa::Char,
    diag::Char,
    threads::Integer,
) where {T}
    side_left = _side_flag(side)
    upper = _uplo_flag(uplo)
    unit = _diag_flag(diag)
    tr, cj = _trans_bools(transa)
    _tri_check(is_trmm ? "trmm!" : "trsm!", A, B, side_left)
    nt = _ws_threads(ws, threads)
    return _ltri!(ws, A, B, T(alpha), side_left, upper, tr, cj, unit, nt, is_trmm)
end

function _gemm_variant_defs(W, LM, J)
    return [
        quote
            function $f(
                ws::$W{T},
                C::$LM{T},
                A::$LM{T},
                B::$LM{T},
                alpha=one(T),
                beta=zero(T);
                threads::Integer=1,
            ) where {T}
                return $J._k_gemm!(ws, C, A, B, alpha, beta, $ta, $tb, threads)
            end
        end for (f, ta, tb) in (
            (:gemm_nn!, 'N', 'N'),
            (:gemm_nt!, 'N', 'T'),
            (:gemm_tn!, 'T', 'N'),
            (:gemm_tt!, 'T', 'T'),
        )
    ]
end

# Method definitions of the workspace-first layout kernels for workspace type
# `W`, evaluated into the module that owns the kernel functions (`JuliaBlas3`
# for Julia workspaces, `Jabr.Zig` for Zig workspaces).
# `LM`: the matrices the workspace functions take (each family's own: Zig
# workspaces never run on Julia matrices and vice versa).
function _ws_kernel_defs(W, LM)
    J = @__MODULE__
    return quote
        """
            gemm!(ws, C::AbstractLayoutMatrix, A, B, alpha=1, beta=0; transa='N', transb='N', threads=1)

        `C = alpha * op(A) * op(B) + beta * C` on layout matrices in any mix of
        `RowMajor`/`ColMajor` storage; dimensions come from the matrices.
        """
        function gemm!(
            ws::$W{T},
            C::$LM{T},
            A::$LM{T},
            B::$LM{T},
            alpha=one(T),
            beta=zero(T);
            transa::Char='N',
            transb::Char='N',
            threads::Integer=1,
        ) where {T}
            return $J._k_gemm!(ws, C, A, B, alpha, beta, transa, transb, threads)
        end
        $(_gemm_variant_defs(W, LM, J)...)
        """
            syrk!(ws, C::AbstractLayoutMatrix, A, alpha=1, beta=0; uplo='L', trans='N', threads=1)

        Triangle `uplo` of `C = alpha * op(A) * op(A)ᵀ + beta * C`.
        """
        function syrk!(
            ws::$W{T},
            C::$LM{T},
            A::$LM{T},
            alpha=one(T),
            beta=zero(T);
            uplo::Char='L',
            trans::Char='N',
            threads::Integer=1,
        ) where {T}
            return $J._k_syrk!(ws, C, A, alpha, beta, uplo, trans, threads)
        end
        syrk_lower!(
            ws::$W{T}, C::$LM{T}, A::$LM{T}, alpha=one(T), beta=zero(T); threads::Integer=1
        ) where {T} = $J._k_syrk!(ws, C, A, alpha, beta, 'L', 'N', threads)
        syrk_upper!(
            ws::$W{T}, C::$LM{T}, A::$LM{T}, alpha=one(T), beta=zero(T); threads::Integer=1
        ) where {T} = $J._k_syrk!(ws, C, A, alpha, beta, 'U', 'N', threads)
        """
            syr2k!(ws, C::AbstractLayoutMatrix, A, B, alpha=1, beta=0; uplo='L', trans='N', threads=1)

        Triangle of `C = alpha*op(A)*op(B)ᵀ + alpha*op(B)*op(A)ᵀ + beta*C`.
        """
        function syr2k!(
            ws::$W{T},
            C::$LM{T},
            A::$LM{T},
            B::$LM{T},
            alpha=one(T),
            beta=zero(T);
            uplo::Char='L',
            trans::Char='N',
            threads::Integer=1,
        ) where {T}
            return $J._k_syr2k!(ws, C, A, B, alpha, beta, uplo, trans, threads)
        end
        """
            herk!(ws, C::AbstractLayoutMatrix, A, alpha=1, beta=0; uplo='L', trans='N', threads=1)

        Hermitian triangle of `C = alpha * op(A) * op(A)ᴴ + beta * C` (real `alpha`, `beta`).
        """
        function herk!(
            ws::$W{T},
            C::$LM{T},
            A::$LM{T},
            alpha=one(real(T)),
            beta=zero(real(T));
            uplo::Char='L',
            trans::Char='N',
            threads::Integer=1,
        ) where {T}
            return $J._k_herk!(ws, C, A, alpha, beta, uplo, trans, threads)
        end
        """
            her2k!(ws, C::AbstractLayoutMatrix, A, B, alpha=1, beta=0; uplo='L', trans='N', threads=1)

        Hermitian triangle of `C = alpha*op(A)*op(B)ᴴ + conj(alpha)*op(B)*op(A)ᴴ + beta*C` (real `beta`).
        """
        function her2k!(
            ws::$W{T},
            C::$LM{T},
            A::$LM{T},
            B::$LM{T},
            alpha=one(T),
            beta=zero(real(T));
            uplo::Char='L',
            trans::Char='N',
            threads::Integer=1,
        ) where {T}
            return $J._k_her2k!(ws, C, A, B, alpha, beta, uplo, trans, threads)
        end
        """
            symm!(ws, C::AbstractLayoutMatrix, A, B, alpha=1, beta=0; side='L', uplo='L', threads=1)

        `C = alpha*A*B + beta*C` (`side='L'`) or `alpha*B*A + beta*C` (`side='R'`)
        with symmetric `A` stored in triangle `uplo` of its own layout.
        """
        function symm!(
            ws::$W{T},
            C::$LM{T},
            A::$LM{T},
            B::$LM{T},
            alpha=one(T),
            beta=zero(T);
            side::Char='L',
            uplo::Char='L',
            threads::Integer=1,
        ) where {T}
            return $J._k_symm!(ws, false, C, A, B, alpha, beta, side, uplo, threads)
        end
        """
            hemm!(ws, C::AbstractLayoutMatrix, A, B, alpha=1, beta=0; side='L', uplo='L', threads=1)

        As `symm!` with Hermitian `A`.
        """
        function hemm!(
            ws::$W{T},
            C::$LM{T},
            A::$LM{T},
            B::$LM{T},
            alpha=one(T),
            beta=zero(T);
            side::Char='L',
            uplo::Char='L',
            threads::Integer=1,
        ) where {T}
            return $J._k_symm!(ws, true, C, A, B, alpha, beta, side, uplo, threads)
        end
        """
            trmm!(ws, A::AbstractLayoutMatrix, B, alpha=1; side='L', uplo='L', transa='N', diag='N', threads=1)

        `B = alpha * op(A) * B` (left) or `alpha * B * op(A)` (right) with
        triangular `A` (triangle `uplo` of its own layout).
        """
        function trmm!(
            ws::$W{T},
            A::$LM{T},
            B::$LM{T},
            alpha=one(T);
            side::Char='L',
            uplo::Char='L',
            transa::Char='N',
            diag::Char='N',
            threads::Integer=1,
        ) where {T}
            return $J._k_tri!(ws, true, A, B, alpha, side, uplo, transa, diag, threads)
        end
        """
            trsm!(ws, A::AbstractLayoutMatrix, B, alpha=1; side='L', uplo='L', transa='N', diag='N', threads=1)

        Solve `op(A) * X = alpha * B` (left) or `X * op(A) = alpha * B` (right)
        in place with triangular `A` (triangle `uplo` of its own layout).
        """
        function trsm!(
            ws::$W{T},
            A::$LM{T},
            B::$LM{T},
            alpha=one(T);
            side::Char='L',
            uplo::Char='L',
            transa::Char='N',
            diag::Char='N',
            threads::Integer=1,
        ) where {T}
            return $J._k_tri!(ws, false, A, B, alpha, side, uplo, transa, diag, threads)
        end
        trsm_lower!(
            ws::$W{T}, L::$LM{T}, X::$LM{T}, alpha=one(T); threads::Integer=1
        ) where {T} = $J._k_tri!(ws, false, L, X, alpha, 'L', 'L', 'N', 'N', threads)
        trsm_upper!(
            ws::$W{T}, U::$LM{T}, X::$LM{T}, alpha=one(T); threads::Integer=1
        ) where {T} = $J._k_tri!(ws, false, U, X, alpha, 'L', 'U', 'N', 'N', threads)
    end
end

# ---------------------------------------------------------------------------
# Shared constructor machinery for the concrete families
# ---------------------------------------------------------------------------

# Defines, inside a family module, the outer constructors and aliases for its
# `LayoutMatrix{T,L}` struct (fields mem, offset, rows, cols, ld). `check(T)`
# is the family's element-type check.
# Constructor argument skipping the Zig element-type check (allocating a
# matrix like an existing one).
struct _SkipEltypeCheck end

function _family_defs(fam::String)
    J = @__MODULE__
    return quote
        const RowMajorMatrix{T} = LayoutMatrix{T,$J.RowMajor}
        const ColMajorMatrix{T} = LayoutMatrix{T,$J.ColMajor}

        $J._rewrap(
            ::LayoutMatrix,
            ::Type{L},
            mem::Memory{T},
            offset::Int,
            rows::Int,
            cols::Int,
            ld::Int,
        ) where {T,L} =
            LayoutMatrix{T,L}($J._SkipEltypeCheck(), mem, offset, rows, cols, ld)
        # A new matrix of the same family for every element type the family
        # has (a Zig type the library lacks throws at construction: Zig
        # matrices never fall back to Julia kernels); others (`Bool` from
        # `map`, `BigFloat`, ...) can only be plain `Matrix`es.
        $J._family_alloc(
            ::LayoutMatrix, ::Type{S}, ::Type{L}, rows::Int, cols::Int
        ) where {S,L} =
            if _supported(S)
                LayoutMatrix{S,L}(undef, rows, cols)
            else
                Matrix{S}(undef, rows, cols)
            end
        # Same element type as the source: a matrix like it, so the result type
        # is concrete and inferable (without the element-type check, which a
        # source wrapped before the library loaded may not pass).
        $J._family_alloc(
            ::LayoutMatrix{S}, ::Type{S}, ::Type{L}, rows::Int, cols::Int
        ) where {S,L} = LayoutMatrix{S,L}(
            $J._SkipEltypeCheck(),
            Memory{S}(undef, Base.checked_mul(max(rows, 0), max(cols, 0))),
            0,
            rows,
            cols,
            max(_inner_of(L, rows, cols), 0),
        )

        LayoutMatrix{T,L}(
            mem::Memory{T}, offset::Integer, rows::Integer, cols::Integer, ld::Integer
        ) where {T,L} = LayoutMatrix{T,L}(mem, Int(offset), Int(rows), Int(cols), Int(ld))

        # Uninitialized dense matrix.
        function LayoutMatrix{T,L}(
            ::UndefInitializer, rows::Integer, cols::Integer
        ) where {T,L}
            r, c = Int(rows), Int(cols)
            mem = Memory{T}(undef, Base.checked_mul(max(r, 0), max(c, 0)))
            return LayoutMatrix{T,L}(mem, 0, r, c, max(_inner_of(L, r, c), 0))
        end

        # Wrap a flat Memory-backed buffer (no copy).
        function LayoutMatrix{T,L}(
            data::AbstractVector{T},
            rows::Integer,
            cols::Integer;
            ld::Integer=_inner_of(L, Int(rows), Int(cols)),
        ) where {T,L}
            mem, off = $J._mem_offset(data)
            A = LayoutMatrix{T,L}(mem, off, Int(rows), Int(cols), Int(ld))
            # The backing Memory may extend past `data` (a short view, or a
            # Vector shrunk in place): the span must fit in `data` itself.
            need = $J._layout_storage_len(
                $J._outer(L, A.rows, A.cols), A.ld, $J._inner(L, A.rows, A.cols)
            )
            length(data) >= need || throw(
                DimensionMismatch(
                    "a $(A.rows)×$(A.cols) matrix with ld $(A.ld) needs $need elements; " *
                    "the buffer has $(length(data))",
                ),
            )
            return A
        end
        LayoutMatrix(
            ::L,
            data::AbstractVector{T},
            rows::Integer,
            cols::Integer;
            ld::Integer=_inner_of(typeof(L()), Int(rows), Int(cols)),
        ) where {T,L<:$J.MemoryLayout} = LayoutMatrix{T,L}(data, rows, cols; ld=ld)
        RowMajorMatrix(
            data::AbstractVector{T}, rows::Integer, cols::Integer; ld::Integer=cols
        ) where {T} = RowMajorMatrix{T}(data, rows, cols; ld=ld)
        ColMajorMatrix(
            data::AbstractVector{T}, rows::Integer, cols::Integer; ld::Integer=rows
        ) where {T} = ColMajorMatrix{T}(data, rows, cols; ld=ld)
        RowMajorMatrix(
            ::Type{T}, data::AbstractVector, rows::Integer, cols::Integer; ld::Integer=cols
        ) where {T} = RowMajorMatrix(convert(Vector{T}, data), rows, cols; ld=ld)
        ColMajorMatrix(
            ::Type{T}, data::AbstractVector, rows::Integer, cols::Integer; ld::Integer=rows
        ) where {T} = ColMajorMatrix(convert(Vector{T}, data), rows, cols; ld=ld)

        # From any matrix: share the storage when it is already Memory-backed
        # in the requested layout (zero-copy, e.g. a `Matrix` as
        # `ColMajorMatrix`, its transpose as `RowMajorMatrix`, or the other
        # family's matrix of the same layout), otherwise copy. `copy=true`
        # always copies.
        LayoutMatrix{T,L}(A::AbstractMatrix; copy::Bool=false) where {T,L} =
            $J._asfamily(LayoutMatrix, T, L, A, copy)
        RowMajorMatrix(A::AbstractMatrix{T}; copy::Bool=false) where {T} =
            RowMajorMatrix{T}(A; copy=copy)
        ColMajorMatrix(A::AbstractMatrix{T}; copy::Bool=false) where {T} =
            ColMajorMatrix{T}(A; copy=copy)
        Base.convert(::Type{LayoutMatrix{T,L}}, A::AbstractMatrix) where {T,L} =
            LayoutMatrix{T,L}(A)
        Base.convert(::Type{LayoutMatrix{T,L}}, A::LayoutMatrix{T,L}) where {T,L} = A

        @inline _inner_of(::Type{$J.RowMajor}, rows::Int, cols::Int) = cols
        @inline _inner_of(::Type{$J.ColMajor}, rows::Int, cols::Int) = rows
    end
end

# Conversion used by the family constructors: share `A`'s storage when it is
# Memory-backed in layout `L` with element type `T`, else copy.
function _asfamily(F::Type, ::Type{T}, ::Type{L}, A::AbstractMatrix, copy::Bool) where {T,L}
    if !copy && eltype(A) === T
        r = _operand(A)
        if r !== nothing && !r[2] && (_iscol(r[1]) == (L === ColMajor))
            M = r[1]
            return F{T,L}(M.mem, M.offset, M.rows, M.cols, M.ld)
        end
    end
    rows, cols = size(A)
    out = F{T,L}(undef, rows, cols)
    @inbounds for j in 1:cols, i in 1:rows
        out[i, j] = A[i, j]
    end
    return out
end

"""
    unbox(A::AbstractLayoutMatrix)

Plain Julia array sharing `A`'s storage: a `Matrix` for an unpadded
column-major matrix, the `transpose` of one for an unpadded row-major matrix
(when LinearAlgebra is loaded; otherwise a `PermutedDimsArray`). Padded
matrices throw `ArgumentError` (use `Matrix(A)` to copy).
"""
function unbox(A::AbstractLayoutMatrix{T,ColMajor}) where {T}
    (A.ld == A.rows || A.rows == 0 || A.cols == 0) || throw(
        ArgumentError("unbox: padded leading dimension cannot be reshaped without a copy"),
    )
    (A.rows == 0 || A.cols == 0) && return Matrix{T}(undef, A.rows, A.cols)
    return Base.wrap(Array, memoryref(A.mem, A.offset + 1), (A.rows, A.cols))
end
function unbox(A::AbstractLayoutMatrix{T,RowMajor}) where {T}
    (A.ld == A.cols || A.rows == 0 || A.cols == 0) || throw(
        ArgumentError("unbox: padded leading dimension cannot be reshaped without a copy"),
    )
    M = if (A.rows == 0 || A.cols == 0)
        Matrix{T}(undef, A.cols, A.rows)
    else
        Base.wrap(Array, memoryref(A.mem, A.offset + 1), (A.cols, A.rows))
    end
    return _lazy_transpose(M)
end
unbox(A::AbstractMatrix) = A

# `transpose(M)` once LinearAlgebra is loaded (the extension installs it);
# Base alone has no lazy matrix transpose, so use a permuted view.
const _TRANSPOSE_HOOK = Ref{Any}(nothing)
function _lazy_transpose(M::Matrix)
    f = _TRANSPOSE_HOOK[]
    return f === nothing ? PermutedDimsArray(M, (2, 1)) : f(M)
end
