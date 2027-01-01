# Ergonomic matrix API on top of the layout-aware BLAS-3 kernels.
#
# Julia matrices are column-major. Every argument is normalized to an
# `AbstractLayoutMatrix` (see `src/layout.jl`) that shares its storage: plain
# and padded column-major matrices become `Julia.ColMajorMatrix`, transposed
# views flip the layout, `conjview`/complex adjoints add a conjugation flag,
# and the Julia/Zig layout matrices pass through. The layout kernels then
# resolve each mix of layouts at compile time onto the row-major drivers of
# the selected backend, so no operand is copied. Other `AbstractMatrix` types
# use generic scalar loops (never copying).
#
# Backend selection: an explicit `ws` picks its backend (a
# `JuliaBlas3.Workspace` runs the Julia kernels, a `Zig.Workspace` the Zig
# kernels); otherwise the output's family decides (a `Zig.LayoutMatrix`
# output uses a cached Zig workspace, anything else a cached Julia one).

export gemm!,
    gemm,
    gemmt!,
    syrk!,
    syrk,
    syr2k!,
    syr2k,
    herk!,
    herk,
    her2k!,
    her2k,
    symm!,
    symm,
    hemm!,
    hemm,
    trmm!,
    trmm,
    trsm!,
    trsm,
    MemoryLayout,
    RowMajor,
    ColMajor,
    AbstractLayoutMatrix,
    RowMajorMatrix,
    ColMajorMatrix,
    ZigRowMajorMatrix,
    ZigColMajorMatrix,
    ZigVector,
    Float80,
    Float128,
    layout,
    rowmajor,
    colmajor,
    unbox,
    storage,
    ConjView,
    TriangularView,
    SymmetricView,
    HermitianView,
    conjview,
    lower,
    upper,
    unitlower,
    unitupper,
    symmetric,
    hermitian,
    AbstractPackedMatrix,
    PackedSymmetric,
    PackedHermitian,
    PackedTriangular,
    ZigPackedSymmetric,
    ZigPackedHermitian,
    ZigPackedTriangular,
    packedlength,
    rankupdate!

"""
    RowMajorMatrix{T} = Jabr.Julia.RowMajorMatrix{T}

Row-major layout matrix on the Julia kernels. See [`Jabr.Julia.LayoutMatrix`](@ref).
"""
const RowMajorMatrix = Julia.RowMajorMatrix
"""
    ColMajorMatrix{T} = Jabr.Julia.ColMajorMatrix{T}

Column-major layout matrix on the Julia kernels. See [`Jabr.Julia.LayoutMatrix`](@ref).
"""
const ColMajorMatrix = Julia.ColMajorMatrix
"""
    ZigRowMajorMatrix{T} = Jabr.Zig.RowMajorMatrix{T}

Row-major layout matrix on the Zig kernels. See [`Jabr.Zig.LayoutMatrix`](@ref).
"""
const ZigRowMajorMatrix = Zig.RowMajorMatrix
"""
    ZigColMajorMatrix{T} = Jabr.Zig.ColMajorMatrix{T}

Column-major layout matrix on the Zig kernels. See [`Jabr.Zig.LayoutMatrix`](@ref).
"""
const ZigColMajorMatrix = Zig.ColMajorMatrix
"""
    ZigVector{T} = Jabr.Zig.LayoutVector{T}

Strided vector on the Zig kernels. See [`Jabr.Zig.LayoutVector`](@ref).
"""
const ZigVector = Zig.LayoutVector
"""
    PackedSymmetric{T,L} = Jabr.Julia.PackedSymmetric{T,L}

Symmetric matrix storing one triangle packed (`n(n+1)/2` elements) on the
Julia kernels; `L` is the packing order (`ColMajor`: column by column as in
BLAS `xSPMV`, `RowMajor`: row by row). Constructors:
`PackedSymmetric(A; uplo=:U, layout=ColMajor)` packs a matrix,
`PackedSymmetric{T}(undef, n; uplo, layout)`, and
`PackedSymmetric(data::Vector, n; uplo, layout)` wraps existing data without
copying. `ZigPackedSymmetric` is the Zig-kernel twin (zero-copy conversion).
"""
const PackedSymmetric = Julia.PackedSymmetric
"""
    PackedHermitian{T,L} = Jabr.Julia.PackedHermitian{T,L}

Hermitian matrix storing one packed triangle (see [`PackedSymmetric`](@ref)).
"""
const PackedHermitian = Julia.PackedHermitian
"""
    PackedTriangular{T,L} = Jabr.Julia.PackedTriangular{T,L}

Triangular matrix storing its packed triangle (`unit=true` for an implicit
unit diagonal); see [`PackedSymmetric`](@ref) for the constructors.
"""
const PackedTriangular = Julia.PackedTriangular
"`ZigPackedSymmetric = Jabr.Zig.PackedSymmetric`: packed symmetric on the Zig kernels."
const ZigPackedSymmetric = Zig.PackedSymmetric
"`ZigPackedHermitian = Jabr.Zig.PackedHermitian`: packed Hermitian on the Zig kernels."
const ZigPackedHermitian = Zig.PackedHermitian
"`ZigPackedTriangular = Jabr.Zig.PackedTriangular`: packed triangular on the Zig kernels."
const ZigPackedTriangular = Zig.PackedTriangular
const Float80 = Zig.Float80
const Float128 = Zig.Float128

const _JLB = JuliaBlas3

# ---------------------------------------------------------------------------
# Normalizing Julia matrices to layout matrices
# ---------------------------------------------------------------------------
#
# Every supported argument is normalized to `(M, cj)` where `M` is an
# `AbstractLayoutMatrix` logically equal to the argument up to conjugation:
# `X == (cj ? conj.(M) : M)`. Transposes are absorbed by reading the same
# buffer in the opposite layout, so `Matrix`, unit-stride `SubArray`, layout
# matrices, `conjview`, and (with LinearAlgebra loaded) any nesting of
# `Transpose`/`Adjoint` around them map to the kernels with zero copies.
# Anything else returns `nothing` and takes the generic scalar fallback.

@inline _flipview(M::AbstractLayoutMatrix{T,L}) where {T,L} =
    _rewrap(M, _flip(L), M.mem, M.offset, M.cols, M.rows, M.ld)

@inline _operand(A::AbstractLayoutMatrix) = (A, false)
@inline function _operand(A::ConjView)
    r = _operand(parent(A))
    r === nothing && return nothing
    return (r[1], !r[2])
end
@inline function _operand(A::AbstractMatrix{T}) where {T}
    Base.require_one_based_indexing(A)
    A isa StridedMatrix{T} || return nothing
    r, c = size(A)
    if r == 0 || c == 0
        mo = _mem_off(A, nothing, 0)
        mo === nothing && return nothing
        return (_jl_unsafe(ColMajor, mo[1], mo[2], r, c, max(r, 0)), false)
    end
    if stride(A, 1) == 1 && stride(A, 2) >= r
        ld = stride(A, 2)
        mo = _mem_off(A, pointer(A), _storage_len(c, ld, r))
        mo === nothing && return nothing
        return (_jl_unsafe(ColMajor, mo[1], mo[2], r, c, ld), false)
    elseif stride(A, 2) == 1 && stride(A, 1) >= c
        ld = stride(A, 1)
        mo = _mem_off(A, pointer(A), _storage_len(r, ld, c))
        mo === nothing && return nothing
        return (_jl_unsafe(RowMajor, mo[1], mo[2], r, c, ld), false)
    end
    return nothing
end
# A strided view of an `Array` is column-major (unit stride along rows) or not
# representable; keeping one layout keeps the result type small.
@inline function _operand(A::SubArray{T,2}) where {T}
    Base.require_one_based_indexing(A)
    _root_array(A) isa Array{T} || return nothing
    A isa StridedMatrix{T} || return nothing
    r, c = size(A)
    if r == 0 || c == 0
        mo = _mem_off(A, nothing, 0)
        return if mo === nothing
            nothing
        else
            (_jl_unsafe(ColMajor, mo[1], mo[2], r, c, r), false)
        end
    end
    (stride(A, 1) == 1 && stride(A, 2) >= r) || return nothing
    ld = stride(A, 2)
    mo = _mem_off(A, pointer(A), _storage_len(c, ld, r))
    mo === nothing && return nothing
    return (_jl_unsafe(ColMajor, mo[1], mo[2], r, c, ld), false)
end

# Dense `Matrix` fast path: its backing `Memory` (one concrete type, no new
# array header, correct even when the array starts at an offset).
@inline function _operand(A::Matrix{T}) where {T}
    off = Base.memoryrefoffset(A.ref) - 1
    return (_jl_unsafe(ColMajor, A.ref.mem, off, size(A, 1), size(A, 2), size(A, 1)), false)
end

# A writable result must be representable without conjugation.
@inline function _output(C::AbstractMatrix)
    r = _operand(C)
    (r === nothing || r[2]) && return nothing
    return r[1]
end

# Dense `Array` that ultimately owns the storage of a view/reshape, if any.
_root_array(A::Array) = A
_root_array(A::SubArray) = _root_array(parent(A))
_root_array(A::Base.ReshapedArray) = _root_array(parent(A))
_root_array(A) = nothing

# `(mem, offset)` of the `len` elements of `A`'s owning `Array` storage that
# start at `base_ptr` (`nothing` = the array start), or `nothing`.
function _mem_off(A::AbstractArray{T}, base_ptr, len::Int) where {T}
    len >= 0 || return nothing
    root = _root_array(A)
    (root === nothing || !(root isa Array{T})) && return nothing
    mem = root.ref.mem
    first = Base.memoryrefoffset(root.ref) - 1
    (len == 0 || base_ptr === nothing) && return (mem, first)
    es = Base.elsize(root)
    es == 0 && return nothing
    p0 = UInt(pointer(root))
    pb = UInt(base_ptr)
    pb >= p0 || return nothing
    diff = pb - p0
    diff % es == 0 || return nothing
    off = first + Int(diff ÷ es)
    off + len <= length(mem) || return nothing
    return (mem, off)
end

# ---------------------------------------------------------------------------
# Explicit layout conversions
# ---------------------------------------------------------------------------

"""
    colmajor(A) -> AbstractLayoutMatrix{T,ColMajor}

Zero-copy column-major layout matrix sharing `A`'s storage: a column-major
strided matrix or view (as a `Julia.ColMajorMatrix`), a column-major layout
matrix of either family (returned as is), or the transpose of row-major
storage. Throws `ArgumentError` when `A` cannot be wrapped without a copy.
"""
function colmajor(A::AbstractMatrix)
    r = _operand(A)
    (r === nothing || r[2] || !_iscol(r[1])) && throw(
        ArgumentError(
            "colmajor: expected column-major strided storage (e.g. Matrix, a unit-stride SubArray, or the transpose of a row-major matrix)",
        ),
    )
    return r[1]
end

"""
    rowmajor(A) -> AbstractLayoutMatrix{T,RowMajor}
    rowmajor(data, rows, cols; ld=cols) -> RowMajorMatrix

Zero-copy row-major layout matrix sharing `A`'s storage (row-major strided
storage, a row-major layout matrix, or the transpose of column-major storage
such as `transpose(colmajor(M))` for a `Matrix` `M`), or of a flat buffer.
"""
function rowmajor(A::AbstractMatrix{T}) where {T}
    r = _operand(A)
    (r === nothing || r[2] || _iscol(r[1])) && throw(
        ArgumentError(
            "rowmajor: expected row-major strided storage or the transpose of column-major storage (a complex adjoint would need conjugation)",
        ),
    )
    return r[1]
end
function rowmajor(data::AbstractVector, rows::Integer, cols::Integer; ld::Integer=cols)
    return RowMajorMatrix(data, rows, cols; ld=ld)
end

# (transpose, conjugate) of a composed option: N, T, C, or J (conjugate only).
@inline _trans_pair(t::Char) = (t == 'T' || t == 'C', t == 'C' || t == 'J')

# ---------------------------------------------------------------------------
# Option parsing, workspace cache, and generic fallbacks
# ---------------------------------------------------------------------------

# Symbol/Char options parse without allocating; strings use the slow path.
@inline function _parse_uplo(u::Union{Symbol,Char})::Symbol
    (u === :L || u === :l || u === :lower || u === 'L' || u === 'l') && return :L
    (u === :U || u === :u || u === :upper || u === 'U' || u === 'u') && return :U
    throw(ArgumentError("uplo must be :L/:U or 'L'/'U'"))
end
@inline _parse_uplo(u) = _parse_uplo(Symbol(
    if lowercase(string(u)) == "lower"
        "L"
    elseif lowercase(string(u)) == "upper"
        "U"
    else
        string(u)
    end,
))
@inline function _parse_side(s::Union{Symbol,Char})::Symbol
    (s === :L || s === :l || s === :left || s === 'L' || s === 'l') && return :L
    (s === :R || s === :r || s === :right || s === 'R' || s === 'r') && return :R
    throw(ArgumentError("side must be :L/:R or 'L'/'R'"))
end
@inline _parse_side(s) = _parse_side(Symbol(lowercase(string(s))))
@inline function _parse_diag(d::Union{Symbol,Char})::Char
    (d === :N || d === :n || d === :non_unit || d === :nonunit || d === 'N' || d === 'n') &&
        return 'N'
    (d === :U || d === :u || d === :unit || d === 'U' || d === 'u') && return 'U'
    throw(ArgumentError("diag must be :N/:U or 'N'/'U'"))
end
@inline _parse_diag(d) = _parse_diag(Symbol(lowercase(string(d))))
@inline function _parse_trans(t::Union{Symbol,Char})::Char
    (t === :N || t === :n || t === 'N' || t === 'n') && return 'N'
    (t === :T || t === :t || t === 'T' || t === 't') && return 'T'
    (t === :C || t === :c || t === 'C' || t === 'c') && return 'C'
    return _parse_trans(string(t))
end
@inline function _parse_trans(t)::Char
    s = uppercase(string(t))
    isempty(s) && throw(ArgumentError("trans must be 'N', 'T', or 'C'"))
    if s[1] == 'N'
        'N'
    elseif s[1] == 'T'
        'T'
    elseif s[1] == 'C'
        'C'
    else
        throw(ArgumentError("trans must be 'N', 'T', or 'C'"))
    end
end
# A zero result for the operands `xs`: on Zig when any operand is (Zig arrays
# combine only with Zig arrays), else a plain array.
@inline function _zeros_matrix(::Type{T}, m, n, xs...) where {T}
    C = _any_on_zig(xs...) ? Zig.ColMajorMatrix{T}(undef, m, n) : Matrix{T}(undef, m, n)
    fill!(C, zero(T))
    return C
end
@inline function _zeros_vector(::Type{T}, n, xs...) where {T}
    y = _any_on_zig(xs...) ? Zig.LayoutVector{T}(undef, n) : Vector{T}(undef, n)
    fill!(y, zero(T))
    return y
end
@inline _uplo_char(u::Symbol) = u === :U ? 'U' : 'L'
@inline _side_char(s::Symbol) = s === :L ? 'L' : 'R'
@inline _swap_uplo(u::Symbol) = u === :L ? :U : :L
@inline _swap_side(s::Symbol) = s === :L ? :R : :L
@inline _proj_real(x::Real) = x
@inline _proj_real(x::Complex) = complex(real(x), zero(real(x)))
@inline _proj_real(x) = (x + conj(x)) / 2

# Validates an explicit `ws` (type and capacity) without choosing a backend.
@inline function _check_ws_arg(::Type{T}, ws, threads::Integer) where {T}
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    ws === nothing && return nothing
    _pick_ws(T, ws, nothing, threads)
    return nothing
end

# Default worker count of every call that does not pass `threads` (the sugar,
# `*`/`mul!`/`ldiv!` & co., `Jabr.BLAS` level 3). Set with
# `Jabr.BLAS.set_num_threads`, like `LinearAlgebra.BLAS.set_num_threads`.
const _DEFAULT_THREADS = Threads.Atomic{Int}(1)
_default_threads() = _DEFAULT_THREADS[]

# Workspace for a sugar call: an explicit `ws` (its type selects the backend)
# or a task-local cached workspace of the output's backend. Dispatch keeps the
# result type concrete.
# The default backend is Zig when the output or any operand is on Zig.
@inline function _pick_ws(
    ::Type{T}, ws::Nothing, oc, threads::Integer, xs::Vararg{Any,N}
) where {T,N}
    return _cached_ws(_default_backend(oc, xs...), T, threads)
end
@inline function _pick_ws(
    ::Type{T},
    ws::Union{_JLB.Workspace{T},Zig.Workspace{T}},
    oc,
    threads::Integer,
    xs::Vararg{Any,N},
) where {T,N}
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    threads <= ws.max_threads ||
        throw(ArgumentError("workspace max_threads=$(ws.max_threads) < requested $threads"))
    return ws
end
@noinline _pick_ws(::Type{T}, ws, oc, threads::Integer, xs...) where {T} = throw(
    ArgumentError(
        "workspace must be a JuliaBlas3.Workspace{$T} or Jabr.Zig.Workspace{$T}, got $(typeof(ws))",
    ),
)

@inline function _default_backend(xs::Vararg{Any,N}) where {N}
    return _any_on_zig(xs...) ? Zig.Workspace : _JLB.Workspace
end

# Whether `x` is a Zig matrix, or a view, wrapper (`transpose`, structured
# views, packed) or reshape of one.
function _on_zig(x)
    return _family_src(x) isa Union{Zig.LayoutMatrix,Zig.LayoutVector} || Zig._zig_backed(x)
end
_on_zig(x::Union{SubArray,Base.ReshapedArray}) = _on_zig(parent(x))
@inline _any_on_zig() = false
@inline _any_on_zig(x, xs::Vararg{Any,N}) where {N} = _on_zig(x) || _any_on_zig(xs...)

# Zig functions take only Zig matrices and vectors: a Zig array next to a
# plain or `Jabr.Julia` array throws (the user converts explicitly). Returns
# (any Zig array, any other array); type-level, so it folds away.
@inline _zig_mix() = (false, false)
@inline function _zig_mix(x, xs::Vararg{Any,N}) where {N}
    z, o = _zig_mix(xs...)
    x isa AbstractArray || return (z, o)
    return _on_zig(x) ? (true, o) : (z, true)
end
@inline function _check_zig_args(xs::Vararg{Any,N}) where {N}
    z, o = _zig_mix(xs...)
    (z && o) && _mixed_zig(xs...)
    # Nor do they mix element types (no silent promotion).
    z && !_same_eltype(_first_eltype(xs...), xs...) && _mixed_zig_eltypes(xs...)
    return nothing
end
@inline _first_eltype() = Union{}
@inline function _first_eltype(x, xs::Vararg{Any,N}) where {N}
    return x isa AbstractArray ? eltype(x) : _first_eltype(xs...)
end
@inline _same_eltype(::Type) = true
@inline function _same_eltype(::Type{T}, x, xs::Vararg{Any,N}) where {T,N}
    return (!(x isa AbstractArray) || eltype(x) === T) && _same_eltype(T, xs...)
end
@noinline function _mixed_zig_eltypes(xs...)
    arrays = filter(x -> x isa AbstractArray, collect(Any, xs))
    return throw(
        ArgumentError(
            "Jabr.Zig: Zig matrices and vectors combine only with Zig matrices and " *
            "vectors of the same element type; got $(join(map(typeof, arrays), ", ")). " *
            "Convert explicitly, e.g. `ZigColMajorMatrix{ComplexF64}(A)`.",
        ),
    )
end
@noinline function _mixed_zig(xs...)
    arrays = filter(x -> x isa AbstractArray, collect(Any, xs))
    return throw(
        ArgumentError(
            "Jabr.Zig: Zig matrices and vectors combine only with Zig matrices and " *
            "vectors; got $(join(map(typeof, arrays), ", ")). Convert the others " *
            "explicitly, e.g. `ZigColMajorMatrix(A)` or `ZigVector(x)`.",
        ),
    )
end

# Arguments the layout kernels cannot take (non-strided views, ...) run the
# generic Julia loops, except on Zig: a Zig workspace, or Zig matrices among
# the arguments, never fall back to Julia.
@noinline function _no_zig_generic(ws, xs...)
    (ws isa Zig.Workspace || (ws === nothing && _any_on_zig(xs...))) || return nothing
    return throw(
        ArgumentError(
            "Jabr.Zig: this operation runs only on the Zig kernels for Zig matrices " *
            "(or a Zig workspace), and an argument is not a strided or layout matrix " *
            "they take (got $(join(map(typeof, xs), ", "))). Copy it into a Zig matrix first.",
        ),
    )
end

_new_ws(::Type{_JLB.Workspace}, ::Type{T}, mt::Int) where {T} = _JLB.Workspace(T, mt)
_new_ws(::Type{Zig.Workspace}, ::Type{T}, mt::Int) where {T} = Zig.Workspace{T}(mt)
_ws_key(::Type{_JLB.Workspace}) = :jabr_workspace
_ws_key(::Type{Zig.Workspace}) = :jabr_zig_workspace

function _cached_ws(::Type{W}, ::Type{T}, threads::Integer) where {W,T}
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    mt = Int(threads)
    storage = task_local_storage()
    key = (_ws_key(W), T)
    cur = get(storage, key, nothing)::Union{Nothing,W{T}}
    if cur === nothing || cur.max_threads < mt
        cur = _new_ws(W, T, mt)
        storage[key] = cur
    end
    return cur
end

function _scale_full_generic!(C::AbstractMatrix{T}, beta) where {T}
    if isone(beta)
        return C
    end
    @inbounds for j in 1:size(C, 2), i in 1:size(C, 1)
        C[i, j] = iszero(beta) ? zero(T) : beta * C[i, j]
    end
    return C
end

function _scale_tri_generic!(
    C::AbstractMatrix{T}, uplo::Symbol, beta; hermitian::Bool=false
) where {T}
    n = size(C, 1)
    upper = uplo === :U
    @inbounds for j in 1:n, i in 1:n
        if (upper && i > j) || (!upper && i < j)
            continue
        end
        v = iszero(beta) ? zero(T) : beta * C[i, j]
        if hermitian && i == j
            v = _proj_real(v)
        end
        C[i, j] = v
    end
    return C
end

function _validate_gemm_sizes(C, A, B)
    m, n = size(C)
    ma, ka = size(A)
    kb, nb = size(B)
    (ma == m && kb == ka && nb == n) || throw(
        DimensionMismatch("gemm!: C is $(m)×$(n), A is $(ma)×$(ka), B is $(kb)×$(nb)")
    )
    return m, n, ka
end

function _gemm_generic!(
    C::AbstractMatrix{T}, A::AbstractMatrix, B::AbstractMatrix, alpha::T, beta::T
) where {T}
    m, n = size(C)
    k = size(A, 2)
    @inbounds for j in 1:n, i in 1:m
        s = zero(T)
        for q in 1:k
            s = muladd(alpha * A[i, q], B[q, j], s)
        end
        C[i, j] = iszero(beta) ? s : muladd(beta, C[i, j], s)
    end
    return C
end

function _validate_rankk(C, A, tr::Char)
    n1, n2 = size(C)
    n1 == n2 || throw(DimensionMismatch("rank-k: C must be square, got $(n1)×$(n2)"))
    n = n1
    ra, ca = size(A)
    if tr == 'N'
        ra == n || throw(
            DimensionMismatch("rank-k: A must have $n rows for trans='N', got $(ra)×$(ca)"),
        )
        return n, ca
    else
        ca == n || throw(
            DimensionMismatch(
                "rank-k: A must have $n columns for trans='$tr', got $(ra)×$(ca)"
            ),
        )
        return n, ra
    end
end

function _syrk_generic!(
    C::AbstractMatrix{T}, A::AbstractMatrix, alpha::T, beta::T, uplo::Symbol, tr::Char
) where {T}
    n = size(C, 1)
    k = size(A, 2)
    upper = uplo === :U
    @inbounds for j in 1:n, i in 1:n
        if (upper && i > j) || (!upper && i < j)
            continue
        end
        s = zero(T)
        if tr == 'N'
            for q in 1:k
                s = muladd(A[i, q], A[j, q], s)
            end
        else
            for q in 1:k
                s = muladd(A[q, i], A[q, j], s)
            end
        end
        t = alpha * s
        C[i, j] = iszero(beta) ? t : muladd(beta, C[i, j], t)
    end
    return C
end

function _herk_generic!(
    C::AbstractMatrix{T}, A::AbstractMatrix, ar, br, uplo::Symbol, tr::Char
) where {T}
    n = size(C, 1)
    k = tr == 'N' ? size(A, 2) : size(A, 1)
    upper = uplo === :U
    @inbounds for j in 1:n, i in 1:n
        if (upper && i > j) || (!upper && i < j)
            continue
        end
        s = zero(T)
        if tr == 'N'
            for q in 1:k
                s = muladd(A[i, q], conj(A[j, q]), s)
            end
        else
            for q in 1:k
                s = muladd(conj(A[q, i]), A[q, j], s)
            end
        end
        t = ar * s
        v = iszero(br) ? t : t + br * C[i, j]
        C[i, j] = i == j ? _proj_real(v) : v
    end
    return C
end

function _syr2k_generic!(
    C::AbstractMatrix{T},
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::T,
    beta::T,
    uplo::Symbol,
    tr::Char,
) where {T}
    n = size(C, 1)
    k = tr == 'N' ? size(A, 2) : size(A, 1)
    upper = uplo === :U
    @inbounds for j in 1:n, i in 1:n
        if (upper && i > j) || (!upper && i < j)
            continue
        end
        s = zero(T)
        if tr == 'N'
            for q in 1:k
                s = muladd(A[i, q], B[j, q], s)
                s = muladd(B[i, q], A[j, q], s)
            end
        else
            for q in 1:k
                s = muladd(A[q, i], B[q, j], s)
                s = muladd(B[q, i], A[q, j], s)
            end
        end
        t = alpha * s
        C[i, j] = iszero(beta) ? t : muladd(beta, C[i, j], t)
    end
    return C
end

function _her2k_generic!(
    C::AbstractMatrix{T},
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::T,
    br,
    uplo::Symbol,
    trc::Char,
) where {T}
    n = size(C, 1)
    k = trc == 'N' ? size(A, 2) : size(A, 1)
    upper = uplo === :U
    ca = conj(alpha)
    @inbounds for j in 1:n, i in 1:n
        if (upper && i > j) || (!upper && i < j)
            continue
        end
        s1 = zero(T)
        s2 = zero(T)
        if trc == 'N'
            for q in 1:k
                s1 = muladd(A[i, q], conj(B[j, q]), s1)
                s2 = muladd(B[i, q], conj(A[j, q]), s2)
            end
        else
            for q in 1:k
                s1 = muladd(conj(A[q, i]), B[q, j], s1)
                s2 = muladd(conj(B[q, i]), A[q, j], s2)
            end
        end
        t = alpha * s1 + ca * s2
        v = iszero(br) ? t : t + br * C[i, j]
        C[i, j] = i == j ? _proj_real(v) : v
    end
    return C
end

@inline function _sym_at(A, i::Int, j::Int, uplo::Symbol, herm::Bool)
    T = eltype(A)
    if i == j
        v = A[i, i]
        return herm ? _proj_real(v) : v
    end
    in_sel = uplo === :U ? i < j : i > j
    if in_sel
        return A[i, j]
    else
        v = A[j, i]
        return herm ? conj(v) : v
    end
end

function _symm_generic!(
    herm::Bool,
    C::AbstractMatrix{T},
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::T,
    beta::T,
    side::Symbol,
    uplo::Symbol,
) where {T}
    m, n = size(C)
    @inbounds for j in 1:n, i in 1:m
        s = zero(T)
        if side === :L
            for q in 1:m
                s = muladd(alpha * _sym_at(A, i, q, uplo, herm), B[q, j], s)
            end
        else
            for q in 1:n
                s = muladd(alpha * B[i, q], _sym_at(A, q, j, uplo, herm), s)
            end
        end
        C[i, j] = iszero(beta) ? s : muladd(beta, C[i, j], s)
    end
    return C
end

@inline function _compose_trans(a::Char, b::Char)::Char
    tr_a, cj_a = _trans_pair(a)
    tr_b, cj_b = _trans_pair(b)
    tr = xor(tr_a, tr_b)
    cj = xor(cj_a, cj_b)
    tr && cj && return 'C'
    tr && return 'T'
    cj && return 'J'
    return 'N'
end

# `(raw, uplo_stored, trans, unit)` of a (possibly wrapped) triangular
# argument: `raw` is the matrix whose `uplo_stored` triangle is used, `trans`
# the composed N/T/C/J operation applied to it, and `unit` whether a wrapper
# asked for a unit diagonal. The LinearAlgebra extension adds methods for its
# wrappers.
_tri_expr(A, sel::Symbol) = (A, sel, 'N', false)
_tri_expr(A::TriangularView, ::Symbol) = _tri_wrap(parent(A), A.upper ? :U : :L, A.unit)
function _tri_expr(A::ConjView, sel::Symbol)
    raw, u, t, un = _tri_expr(parent(A), sel)
    return (raw, u, _compose_trans('J', t), un)
end
@inline _tri_unit(r, unit::Bool) = (r[1], r[2], r[3], r[4] | unit)

# A triangular wrapper selecting triangle `sel` of `P`. When `P` is itself a
# triangular wrapper of the opposite triangle the matrix is diagonal, which is
# not a triangular operand of the kernels: throw rather than use either one.
function _tri_wrap(P, sel::Symbol, unit::Bool)
    r = _tri_expr(P, sel)
    eff = r[3] in ('T', 'C') ? (r[2] === :U ? :L : :U) : r[2]
    eff === sel || throw(
        ArgumentError(
            "Jabr: a triangular wrapper around the opposite triangle (such as " *
            "`UpperTriangular(LowerTriangular(A))`) is diagonal, not a triangular " *
            "operand; got $(typeof(P)) under a $(sel === :U ? "upper" : "lower") " *
            "wrapper. Materialize it first.",
        ),
    )
    return _tri_unit(r, unit)
end

function _tri_dense(
    ::Type{T}, raw::AbstractMatrix, uplo::Symbol, tr::Char, unit::Bool
) where {T}
    n = size(raw, 1)
    X = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        if (uplo === :L && i >= j) || (uplo === :U && i <= j)
            if i == j
                X[i, j] = unit ? one(T) : T(raw[i, j])
            else
                X[i, j] = T(raw[i, j])
            end
        else
            X[i, j] = zero(T)
        end
    end
    if tr == 'N'
        return X
    elseif tr == 'T'
        return transpose(X)
    elseif tr == 'C'
        return adjoint(X)
    else
        return conj.(X)
    end
end

function _trmm_generic!(
    A::AbstractMatrix,
    B::AbstractMatrix,
    m::Int,
    n::Int,
    alpha,
    side::Symbol,
    uplo::Symbol,
    tr::Char,
    diag::Char,
)
    T = eltype(B)
    Tmat = _tri_dense(T, A, uplo, tr, diag == 'U')
    Y = Matrix{T}(undef, m, n)
    @inbounds for j in 1:n, i in 1:m
        s = zero(T)
        if side === :L
            for q in 1:m
                s = muladd(Tmat[i, q], B[q, j], s)
            end
        else
            for q in 1:n
                s = muladd(B[i, q], Tmat[q, j], s)
            end
        end
        Y[i, j] = alpha * s
    end
    copyto!(B, Y)
    return B
end

function _trsm_generic!(
    A::AbstractMatrix,
    B::AbstractMatrix,
    m::Int,
    n::Int,
    alpha,
    side::Symbol,
    uplo::Symbol,
    tr::Char,
    diag::Char,
)
    T = eltype(B)
    Tmat = _tri_dense(T, A, uplo, tr, diag == 'U')
    # Determine whether Tmat is upper or lower triangular.
    tr_flips = (tr == 'T' || tr == 'C')
    upper = tr_flips ? (uplo === :L) : (uplo === :U)
    unit = diag == 'U'
    Y = Matrix{T}(undef, m, n)
    if side === :L
        # Solve Tmat * Y = alpha * B.
        if !unit
            @inbounds for j in 1:n
                for i in (upper ? (m:-1:1) : (1:m))
                    s = T(alpha) * T(B[i, j])
                    if upper
                        for q in (i + 1):m
                            s -= Tmat[i, q] * Y[q, j]
                        end
                        Y[i, j] = s / Tmat[i, i]
                    else
                        for q in 1:(i - 1)
                            s -= Tmat[i, q] * Y[q, j]
                        end
                        Y[i, j] = s / Tmat[i, i]
                    end
                end
            end
        else
            # With unit diagonal Tmat's diagonal is already one.
            if upper
                @inbounds for j in 1:n
                    for i in m:-1:1
                        s = T(alpha) * T(B[i, j])
                        for q in (i + 1):m
                            s -= Tmat[i, q] * Y[q, j]
                        end
                        Y[i, j] = s
                    end
                end
            else
                @inbounds for j in 1:n
                    for i in 1:m
                        s = T(alpha) * T(B[i, j])
                        for q in 1:(i - 1)
                            s -= Tmat[i, q] * Y[q, j]
                        end
                        Y[i, j] = s
                    end
                end
            end
        end
    else
        # Solve Y * Tmat = alpha * B, i.e. Tmatᵀ * Yᵀ = alpha * Bᵀ.
        Bt = Matrix{T}(undef, n, m)
        @inbounds for i in 1:m, j in 1:n
            Bt[j, i] = T(alpha) * T(B[i, j])
        end
        Tt = transpose(Tmat)
        Yt = Matrix{T}(undef, n, m)
        # Tt has the opposite triangle orientation.
        upper_t = !upper
        if !unit
            if upper_t
                @inbounds for i in 1:m
                    for j in n:-1:1
                        s = Bt[j, i]
                        for q in (j + 1):n
                            s -= Tt[j, q] * Yt[q, i]
                        end
                        Yt[j, i] = s / Tt[j, j]
                    end
                end
            else
                @inbounds for i in 1:m
                    for j in 1:n
                        s = Bt[j, i]
                        for q in 1:(j - 1)
                            s -= Tt[j, q] * Yt[q, i]
                        end
                        Yt[j, i] = s / Tt[j, j]
                    end
                end
            end
        else
            if upper_t
                @inbounds for i in 1:m
                    for j in n:-1:1
                        s = Bt[j, i]
                        for q in (j + 1):n
                            s -= Tt[j, q] * Yt[q, i]
                        end
                        Yt[j, i] = s
                    end
                end
            else
                @inbounds for i in 1:m
                    for j in 1:n
                        s = Bt[j, i]
                        for q in 1:(j - 1)
                            s -= Tt[j, q] * Yt[q, i]
                        end
                        Yt[j, i] = s
                    end
                end
            end
        end
        @inbounds for i in 1:m, j in 1:n
            Y[i, j] = Yt[j, i]
        end
    end
    copyto!(B, Y)
    return B
end

function _mirror_tri!(C::AbstractMatrix{T}, uplo::Symbol, herm::Bool) where {T}
    n = size(C, 1)
    if uplo === :L
        @inbounds for j in 1:n, i in 1:n
            if i > j
                C[j, i] = herm ? conj(C[i, j]) : C[i, j]
            end
        end
    else
        @inbounds for j in 1:n, i in 1:n
            if i < j
                C[j, i] = herm ? conj(C[i, j]) : C[i, j]
            end
        end
    end
    return C
end

# ---------------------------------------------------------------------------
# GEMM
# ---------------------------------------------------------------------------

function _gemm_impl!(
    C::AbstractMatrix{T},
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha,
    beta,
    threads::Integer,
    ws,
) where {T}
    Base.require_one_based_indexing(C, A, B)
    eltype(A) === T && eltype(B) === T || throw(
        ArgumentError(
            "gemm!: C, A, and B must have the same element type (got $T, $(eltype(A)), $(eltype(B)))",
        ),
    )
    m, n, k = _validate_gemm_sizes(C, A, B)
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    _check_ws_arg(T, ws, threads)
    a = T(alpha)
    b = T(beta)
    (m == 0 || n == 0) && return C
    oc = _output(C)
    oa = _operand(A)
    ob = _operand(B)
    # Zig matrices run only the Zig kernels: no generic fallback.
    _check_zig_args(C, A, B)

    (oc === nothing || oa === nothing || ob === nothing) && _no_zig_generic(ws, C, A, B)
    if oc !== nothing && oa !== nothing && ob !== nothing
        w = _pick_ws(T, ws, oc, threads, C, A, B)
        _lgemm!(
            w, oc, oa[1], false, oa[2], ob[1], false, ob[2], a, b, _ws_threads(w, threads)
        )
        return C
    end
    if k == 0 || iszero(a)
        _scale_full_generic!(C, b)
        return C
    end
    _gemm_generic!(C, A, B, a, b)
    return C
end

# GEMMT: triangle `uplo` of C = alpha*A*B + beta*C (A/B may be transposed or
# conjugated views; the other triangle of C is not touched).
function _gemmt_impl!(
    C::AbstractMatrix{T},
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha,
    beta,
    upper::Bool,
    ws;
    threads::Integer=_default_threads(),
) where {T}
    Base.require_one_based_indexing(C, A, B)
    eltype(A) === T && eltype(B) === T || throw(
        ArgumentError(
            "gemmt!: C, A, and B must have the same element type (got $T, $(eltype(A)), $(eltype(B)))",
        ),
    )
    m, n, k = _validate_gemm_sizes(C, A, B)
    m == n || throw(DimensionMismatch("gemmt!: C must be square, got $(size(C))"))
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    _check_ws_arg(T, ws, threads)
    a = T(alpha)
    b = T(beta)
    n == 0 && return C
    oc = _output(C)
    oa = _operand(A)
    ob = _operand(B)
    # Zig matrices run only the Zig kernels: no generic fallback.
    _check_zig_args(C, A, B)

    (oc === nothing || oa === nothing || ob === nothing) && _no_zig_generic(ws, C, A, B)
    if oc !== nothing && oa !== nothing && ob !== nothing
        w = _pick_ws(T, ws, oc, threads, C, A, B)
        _lgemmt!(
            w,
            oc,
            upper,
            oa[1],
            false,
            oa[2],
            ob[1],
            false,
            ob[2],
            a,
            b,
            _ws_threads(w, threads),
        )
        return C
    end
    # Strong zero: alpha == 0 (or k == 0) scales the triangle by beta
    # without reading A/B, so NaN/Inf operands cannot leak into C.
    if k == 0 || iszero(a)
        isone(b) || _scale_tri_generic!(C, upper ? :U : :L, b)
        return C
    end
    @inbounds for j in 1:n, i in (upper ? (1:j) : (j:n))
        acc = zero(T)
        for l in 1:k
            acc += A[i, l] * B[l, j]
        end
        C[i, j] = iszero(b) ? a * acc : a * acc + b * C[i, j]
    end
    return C
end

"""
    gemmt!(C, A, B, alpha=true, beta=false; uplo=:U, threads=BLAS.get_num_threads(), ws=nothing) -> C

Triangle `uplo` (`:U`/`:L`) of `C = alpha * A * B + beta * C`; the other
triangle of `C` is not referenced. `A`/`B` may be transposed or conjugated
views (`transpose`, `conjview`, `adjoint`); layout matrices of either family,
`Matrix` and strided views all run on the kernels.
"""
function gemmt!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number=true,
    beta::Number=false;
    uplo=:U,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _gemmt_impl!(C, A, B, alpha, beta, _parse_uplo(uplo) === :U, ws; threads=threads)
end

# ---------------------------------------------------------------------------
# SYRK / HERK / SYR2K / HER2K
# ---------------------------------------------------------------------------

function _syrk_impl!(
    C::AbstractMatrix{T}, A::AbstractMatrix, alpha, beta, uplo, trans, threads::Integer, ws
) where {T}
    Base.require_one_based_indexing(C, A)
    eltype(A) === T || throw(
        ArgumentError(
            "syrk!: C and A must have the same element type (got $T, $(eltype(A)))"
        ),
    )
    u = _parse_uplo(uplo)
    tr = _parse_trans(trans)
    tr == 'C' && throw(
        ArgumentError("syrk!: trans must be :N or :T (use herk! for Hermitian updates)")
    )
    n, k = _validate_rankk(C, A, tr)
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    _check_ws_arg(T, ws, threads)
    a = T(alpha)
    b = T(beta)
    n == 0 && return C
    oc = _output(C)
    oa = _operand(A)
    # Zig matrices run only the Zig kernels: no generic fallback.
    _check_zig_args(C, A)

    (oc === nothing || oa === nothing) && _no_zig_generic(ws, C, A)
    if oc !== nothing && oa !== nothing
        w = _pick_ws(T, ws, oc, threads, C, A)
        _lrankk!(
            w,
            oc,
            u === :U,
            false,
            oa[1],
            tr == 'T',
            oa[2],
            nothing,
            false,
            false,
            a,
            b,
            _ws_threads(w, threads),
        )
        return C
    end
    if k == 0 || iszero(a)
        _scale_tri_generic!(C, u, b)
        return C
    end
    _syrk_generic!(C, A, a, b, u, tr)
    return C
end

function _herk_impl!(
    C::AbstractMatrix{T}, A::AbstractMatrix, alpha, beta, uplo, trans, threads::Integer, ws
) where {T}
    Base.require_one_based_indexing(C, A)
    eltype(A) === T || throw(
        ArgumentError(
            "herk!: C and A must have the same element type (got $T, $(eltype(A)))"
        ),
    )
    u = _parse_uplo(uplo)
    trc = _parse_trans(trans)
    tr = trc == 'N' ? 'N' : 'C'
    n, k = _validate_rankk(C, A, tr)
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    _check_ws_arg(T, ws, threads)
    ar = convert(real(T), alpha)
    br = convert(real(T), beta)
    a = T(ar)
    b = T(br)
    n == 0 && return C
    oc = _output(C)
    oa = _operand(A)
    # Zig matrices run only the Zig kernels: no generic fallback.
    _check_zig_args(C, A)

    (oc === nothing || oa === nothing) && _no_zig_generic(ws, C, A)
    if oc !== nothing && oa !== nothing
        t = tr == 'C'
        w = _pick_ws(T, ws, oc, threads, C, A)
        _lrankk!(
            w,
            oc,
            u === :U,
            true,
            oa[1],
            t,
            xor(oa[2], t),
            nothing,
            false,
            false,
            a,
            b,
            _ws_threads(w, threads),
        )
        return C
    end
    if k == 0 || iszero(ar)
        _scale_tri_generic!(C, u, b; hermitian=true)
        return C
    end
    _herk_generic!(C, A, ar, br, u, tr)
    return C
end

function _syr2k_impl!(
    C::AbstractMatrix{T},
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha,
    beta,
    uplo,
    trans,
    threads::Integer,
    ws,
) where {T}
    Base.require_one_based_indexing(C, A, B)
    eltype(A) === T && eltype(B) === T ||
        throw(ArgumentError("syr2k!: C, A, B must have the same element type"))
    u = _parse_uplo(uplo)
    tr = _parse_trans(trans)
    tr == 'C' && throw(ArgumentError("syr2k!: trans must be :N or :T"))
    n, k = _validate_rankk(C, A, tr)
    size(B) == size(A) || throw(
        DimensionMismatch("syr2k!: A is $(size(A)), B is $(size(B)); sizes must match")
    )
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    _check_ws_arg(T, ws, threads)
    a = T(alpha)
    b = T(beta)
    n == 0 && return C
    oc = _output(C)
    oa = _operand(A)
    ob = _operand(B)
    # Zig matrices run only the Zig kernels: no generic fallback.
    _check_zig_args(C, A, B)

    (oc === nothing || oa === nothing || ob === nothing) && _no_zig_generic(ws, C, A, B)
    if oc !== nothing && oa !== nothing && ob !== nothing
        t = tr == 'T'
        w = _pick_ws(T, ws, oc, threads, C, A, B)
        _lrankk!(
            w,
            oc,
            u === :U,
            false,
            oa[1],
            t,
            oa[2],
            ob[1],
            t,
            ob[2],
            a,
            b,
            _ws_threads(w, threads),
        )
        return C
    end
    if k == 0 || iszero(a)
        _scale_tri_generic!(C, u, b)
        return C
    end
    _syr2k_generic!(C, A, B, a, b, u, tr)
    return C
end

function _her2k_impl!(
    C::AbstractMatrix{T},
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha,
    beta,
    uplo,
    trans,
    threads::Integer,
    ws,
) where {T}
    Base.require_one_based_indexing(C, A, B)
    eltype(A) === T && eltype(B) === T ||
        throw(ArgumentError("her2k!: C, A, B must have the same element type"))
    u = _parse_uplo(uplo)
    trc = _parse_trans(trans)
    tr = trc == 'N' ? 'N' : 'C'
    n, k = _validate_rankk(C, A, tr)
    size(B) == size(A) || throw(
        DimensionMismatch("her2k!: A is $(size(A)), B is $(size(B)); sizes must match")
    )
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    _check_ws_arg(T, ws, threads)
    a = T(alpha)
    br = convert(real(T), beta)
    n == 0 && return C
    oc = _output(C)
    oa = _operand(A)
    ob = _operand(B)
    # Zig matrices run only the Zig kernels: no generic fallback.
    _check_zig_args(C, A, B)

    (oc === nothing || oa === nothing || ob === nothing) && _no_zig_generic(ws, C, A, B)
    if oc !== nothing && oa !== nothing && ob !== nothing
        t = tr == 'C'
        w = _pick_ws(T, ws, oc, threads, C, A, B)
        _lrankk!(
            w,
            oc,
            u === :U,
            true,
            oa[1],
            t,
            xor(oa[2], t),
            ob[1],
            t,
            xor(ob[2], t),
            a,
            T(br),
            _ws_threads(w, threads),
        )
        return C
    end
    if k == 0 || iszero(a)
        _scale_tri_generic!(C, u, T(br); hermitian=true)
        return C
    end
    _her2k_generic!(C, A, B, a, br, u, trc)
    return C
end

# ---------------------------------------------------------------------------
# SYMM / HEMM
# ---------------------------------------------------------------------------

function _symm_impl!(
    herm::Bool,
    C::AbstractMatrix{T},
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha,
    beta,
    side,
    uplo,
    threads::Integer,
    ws,
) where {T}
    Base.require_one_based_indexing(C, A, B)
    name = herm ? "hemm!" : "symm!"
    eltype(A) === T && eltype(B) === T ||
        throw(ArgumentError("$name: C, A, B must have the same element type"))
    sd = _parse_side(side)
    u = _parse_uplo(uplo)
    m, n = size(C)
    size(B) == (m, n) ||
        throw(DimensionMismatch("$name: B must have size $(m)×$(n), got $(size(B))"))
    ad = sd === :L ? m : n
    size(A) == (ad, ad) ||
        throw(DimensionMismatch("$name: A must be $(ad)×$(ad), got $(size(A))"))
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    _check_ws_arg(T, ws, threads)
    a = T(alpha)
    b = T(beta)
    (m == 0 || n == 0) && return C
    oc = _output(C)
    oa = _operand(A)
    ob = _operand(B)
    # Zig matrices run only the Zig kernels: no generic fallback.
    _check_zig_args(C, A, B)

    (oc === nothing || oa === nothing || ob === nothing) && _no_zig_generic(ws, C, A, B)
    if oc !== nothing && oa !== nothing && ob !== nothing
        w = _pick_ws(T, ws, oc, threads, C, A, B)
        _lsymm!(
            w,
            oc,
            oa[1],
            oa[2],
            ob[1],
            false,
            ob[2],
            a,
            b,
            sd === :L,
            u === :U,
            herm,
            _ws_threads(w, threads),
        )
        return C
    end
    if iszero(a)
        _scale_full_generic!(C, b)
        return C
    end
    _symm_generic!(herm, C, A, B, a, b, sd, u)
    return C
end

# ---------------------------------------------------------------------------
# TRMM / TRSM
# ---------------------------------------------------------------------------

@inline _flip_uplo(u::Symbol) = u === :L ? :U : :L

function _tri_impl!(
    is_trmm::Bool,
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha,
    side,
    uplo,
    transa,
    diag,
    threads::Integer,
    ws,
)
    Base.require_one_based_indexing(A, B)
    name = is_trmm ? "trmm!" : "trsm!"
    T = eltype(B)
    eltype(A) === T ||
        throw(ArgumentError("$name: A and B must have the same element type"))
    sd = _parse_side(side)
    u = _parse_uplo(uplo)
    tra = _parse_trans(transa)
    dg = _parse_diag(diag)
    m, n = size(B)
    ad = sd === :L ? m : n
    size(A) == (ad, ad) ||
        throw(DimensionMismatch("$name: A must be $(ad)×$(ad), got $(size(A))"))
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    _check_ws_arg(T, ws, threads)
    a = T(alpha)
    (m == 0 || n == 0) && return B
    raw, uplo_stored, tr_wrapped, unit_wrapped = _tri_expr(A, u)
    unit_wrapped && (dg = 'U')
    size(raw) == (ad, ad) ||
        throw(DimensionMismatch("$name: A must be $(ad)×$(ad), got $(size(raw))"))
    tr = _compose_trans(tra, tr_wrapped)
    ox = _output(B)
    oa = _operand(raw)
    # Zig matrices run only the Zig kernels: no generic fallback.
    _check_zig_args(B, A)

    (ox === nothing || oa === nothing) && _no_zig_generic(ws, B, A)
    if ox !== nothing && oa !== nothing
        t, c = _trans_pair(tr)
        w = _pick_ws(T, ws, ox, threads, B, A)
        _ltri!(
            w,
            oa[1],
            ox,
            a,
            sd === :L,
            uplo_stored === :U,
            t,
            xor(c, oa[2]),
            dg == 'U',
            _ws_threads(w, threads),
            is_trmm,
        )
        return B
    end
    if iszero(a)
        _scale_full_generic!(B, zero(T))
        return B
    end
    if is_trmm
        _trmm_generic!(raw, B, m, n, a, sd, uplo_stored, tr, dg)
    else
        _trsm_generic!(raw, B, m, n, a, sd, uplo_stored, tr, dg)
    end
    return B
end
function _trmm_impl!(A, B, alpha, side, uplo, transa, diag, threads, ws)
    return _tri_impl!(true, A, B, alpha, side, uplo, transa, diag, threads, ws)
end
function _trsm_impl!(A, B, alpha, side, uplo, transa, diag, threads, ws)
    return _tri_impl!(false, A, B, alpha, side, uplo, transa, diag, threads, ws)
end

# ---------------------------------------------------------------------------
# Public mutating functions
# ---------------------------------------------------------------------------

function gemm!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix;
    alpha=one(eltype(C)),
    beta=zero(eltype(C)),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _gemm_impl!(C, A, B, alpha, beta, threads, ws)
end
function gemm!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number;
    beta=zero(eltype(C)),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _gemm_impl!(C, A, B, alpha, beta, threads, ws)
end
function gemm!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number,
    beta::Number;
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _gemm_impl!(C, A, B, alpha, beta, threads, ws)
end
function gemm(
    A::AbstractMatrix,
    B::AbstractMatrix;
    alpha=one(promote_type(eltype(A), eltype(B))),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    _check_zig_args(A, B)  # before any promotion
    T = promote_type(eltype(A), eltype(B))
    A2 = eltype(A) === T ? A : Matrix{T}(A)
    B2 = eltype(B) === T ? B : Matrix{T}(B)
    C = _zeros_matrix(T, size(A, 1), size(B, 2), A, B)
    _gemm_impl!(C, A2, B2, alpha, zero(T), threads, ws)
    return C
end
function gemm(
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number;
    threads::Integer=_default_threads(),
    ws=nothing,
)
    _check_zig_args(A, B)  # before any promotion
    T = promote_type(eltype(A), eltype(B))
    A2 = eltype(A) === T ? A : Matrix{T}(A)
    B2 = eltype(B) === T ? B : Matrix{T}(B)
    C = _zeros_matrix(T, size(A, 1), size(B, 2), A, B)
    _gemm_impl!(C, A2, B2, alpha, zero(T), threads, ws)
    return C
end
function syrk!(
    C::AbstractMatrix,
    A::AbstractMatrix;
    uplo=:L,
    trans=:N,
    alpha=one(eltype(C)),
    beta=zero(eltype(C)),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _syrk_impl!(C, A, alpha, beta, uplo, trans, threads, ws)
end
function syrk!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    alpha::Number;
    uplo=:L,
    trans=:N,
    beta=zero(eltype(C)),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _syrk_impl!(C, A, alpha, beta, uplo, trans, threads, ws)
end
function syrk!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    alpha::Number,
    beta::Number;
    uplo=:L,
    trans=:N,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _syrk_impl!(C, A, alpha, beta, uplo, trans, threads, ws)
end
function herk!(
    C::AbstractMatrix,
    A::AbstractMatrix;
    uplo=:L,
    trans=:N,
    alpha=one(real(eltype(C))),
    beta=zero(real(eltype(C))),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _herk_impl!(C, A, alpha, beta, uplo, trans, threads, ws)
end
function herk!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    alpha::Number;
    uplo=:L,
    trans=:N,
    beta=zero(real(eltype(C))),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _herk_impl!(C, A, alpha, beta, uplo, trans, threads, ws)
end
function herk!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    alpha::Number,
    beta::Number;
    uplo=:L,
    trans=:N,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _herk_impl!(C, A, alpha, beta, uplo, trans, threads, ws)
end
function syr2k!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix;
    uplo=:L,
    trans=:N,
    alpha=one(eltype(C)),
    beta=zero(eltype(C)),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _syr2k_impl!(C, A, B, alpha, beta, uplo, trans, threads, ws)
end
function syr2k!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number;
    uplo=:L,
    trans=:N,
    beta=zero(eltype(C)),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _syr2k_impl!(C, A, B, alpha, beta, uplo, trans, threads, ws)
end
function syr2k!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number,
    beta::Number;
    uplo=:L,
    trans=:N,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _syr2k_impl!(C, A, B, alpha, beta, uplo, trans, threads, ws)
end
function her2k!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix;
    uplo=:L,
    trans=:N,
    alpha=one(eltype(C)),
    beta=zero(real(eltype(C))),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _her2k_impl!(C, A, B, alpha, beta, uplo, trans, threads, ws)
end
function her2k!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number;
    uplo=:L,
    trans=:N,
    beta=zero(real(eltype(C))),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _her2k_impl!(C, A, B, alpha, beta, uplo, trans, threads, ws)
end
function her2k!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number,
    beta::Number;
    uplo=:L,
    trans=:N,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _her2k_impl!(C, A, B, alpha, beta, uplo, trans, threads, ws)
end
function symm!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix;
    side=:L,
    uplo=:L,
    alpha=one(eltype(C)),
    beta=zero(eltype(C)),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _symm_impl!(false, C, A, B, alpha, beta, side, uplo, threads, ws)
end
function symm!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number;
    side=:L,
    uplo=:L,
    beta=zero(eltype(C)),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _symm_impl!(false, C, A, B, alpha, beta, side, uplo, threads, ws)
end
function symm!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number,
    beta::Number;
    side=:L,
    uplo=:L,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _symm_impl!(false, C, A, B, alpha, beta, side, uplo, threads, ws)
end
function hemm!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix;
    side=:L,
    uplo=:L,
    alpha=one(eltype(C)),
    beta=zero(eltype(C)),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _symm_impl!(true, C, A, B, alpha, beta, side, uplo, threads, ws)
end
function hemm!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number;
    side=:L,
    uplo=:L,
    beta=zero(eltype(C)),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _symm_impl!(true, C, A, B, alpha, beta, side, uplo, threads, ws)
end
function hemm!(
    C::AbstractMatrix,
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number,
    beta::Number;
    side=:L,
    uplo=:L,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _symm_impl!(true, C, A, B, alpha, beta, side, uplo, threads, ws)
end
function trmm!(
    A::AbstractMatrix,
    B::AbstractMatrix;
    side=:L,
    uplo=:L,
    transa=:N,
    diag=:N,
    alpha=one(eltype(B)),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _trmm_impl!(A, B, alpha, side, uplo, transa, diag, threads, ws)
end
function trmm!(
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number;
    side=:L,
    uplo=:L,
    transa=:N,
    diag=:N,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _trmm_impl!(A, B, alpha, side, uplo, transa, diag, threads, ws)
end
function trsm!(
    A::AbstractMatrix,
    B::AbstractMatrix;
    side=:L,
    uplo=:L,
    transa=:N,
    diag=:N,
    alpha=one(eltype(B)),
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _trsm_impl!(A, B, alpha, side, uplo, transa, diag, threads, ws)
end
function trsm!(
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha::Number;
    side=:L,
    uplo=:L,
    transa=:N,
    diag=:N,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return _trsm_impl!(A, B, alpha, side, uplo, transa, diag, threads, ws)
end

# ---------------------------------------------------------------------------
# Non-mutating convenience wrappers
# ---------------------------------------------------------------------------

function syrk(
    A::AbstractMatrix,
    alpha=one(eltype(A));
    uplo=:L,
    trans=:N,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    T = eltype(A)
    u = _parse_uplo(uplo)
    tr = _parse_trans(trans)
    n = tr == 'N' ? size(A, 1) : size(A, 2)
    C = _zeros_matrix(T, n, n, A)
    syrk!(C, A, T(alpha), zero(T); uplo=u, trans=tr, threads=threads, ws=ws)
    _mirror_tri!(C, u, false)
    return C
end
function herk(
    A::AbstractMatrix,
    alpha=one(real(eltype(A)));
    uplo=:L,
    trans=:N,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    T = eltype(A)
    u = _parse_uplo(uplo)
    trc = _parse_trans(trans)
    tr = trc == 'N' ? 'N' : 'C'
    n = tr == 'N' ? size(A, 1) : size(A, 2)
    C = _zeros_matrix(T, n, n, A)
    herk!(
        C,
        A,
        convert(real(T), alpha),
        zero(real(T));
        uplo=u,
        trans=trans,
        threads=threads,
        ws=ws,
    )
    _mirror_tri!(C, u, true)
    return C
end
function syr2k(
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha=one(eltype(A));
    uplo=:L,
    trans=:N,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    T = eltype(A)
    u = _parse_uplo(uplo)
    tr = _parse_trans(trans)
    n = tr == 'N' ? size(A, 1) : size(A, 2)
    C = _zeros_matrix(T, n, n, A, B)
    syr2k!(C, A, B, T(alpha), zero(T); uplo=u, trans=tr, threads=threads, ws=ws)
    _mirror_tri!(C, u, false)
    return C
end
function her2k(
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha=one(eltype(A));
    uplo=:L,
    trans=:N,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    T = eltype(A)
    u = _parse_uplo(uplo)
    trc = _parse_trans(trans)
    tr = trc == 'N' ? 'N' : 'C'
    n = tr == 'N' ? size(A, 1) : size(A, 2)
    C = _zeros_matrix(T, n, n, A, B)
    her2k!(C, A, B, T(alpha), zero(real(T)); uplo=u, trans=trans, threads=threads, ws=ws)
    _mirror_tri!(C, u, true)
    return C
end
function symm(
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha=one(eltype(B));
    side=:L,
    uplo=:L,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    _check_zig_args(A, B)  # before any promotion
    T = promote_type(eltype(A), eltype(B))
    A2 = eltype(A) === T ? A : Matrix{T}(A)
    B2 = eltype(B) === T ? B : Matrix{T}(B)
    C = _zeros_matrix(T, size(B, 1), size(B, 2), A, B)
    symm!(C, A2, B2, T(alpha), zero(T); side=side, uplo=uplo, threads=threads, ws=ws)
    return C
end
function hemm(
    A::AbstractMatrix,
    B::AbstractMatrix,
    alpha=one(eltype(B));
    side=:L,
    uplo=:L,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    _check_zig_args(A, B)  # before any promotion
    T = promote_type(eltype(A), eltype(B))
    A2 = eltype(A) === T ? A : Matrix{T}(A)
    B2 = eltype(B) === T ? B : Matrix{T}(B)
    C = _zeros_matrix(T, size(B, 1), size(B, 2), A, B)
    hemm!(C, A2, B2, T(alpha), zero(T); side=side, uplo=uplo, threads=threads, ws=ws)
    return C
end
function trmm(A::AbstractMatrix, B::AbstractMatrix, alpha=one(eltype(B)); kwargs...)
    X = copy(B)
    return trmm!(A, X, alpha; kwargs...)
end
function trsm(A::AbstractMatrix, B::AbstractMatrix, alpha=one(eltype(B)); kwargs...)
    X = copy(B)
    return trsm!(A, X, alpha; kwargs...)
end

# ---------------------------------------------------------------------------
# Docstrings of the BLAS-3 sugar
# ---------------------------------------------------------------------------

const _SUGAR_COMMON = """
Operands may be any `AbstractMatrix`: `Matrix`, strided views, `transpose`/
`adjoint` wrappers, `conjview`, or layout matrices of either family (zero-copy
where the storage allows). The output's type selects the backend: a
`Jabr.Zig` output runs the Zig kernels, anything else the Julia kernels.
`threads` sets the worker count (default
[`Jabr.BLAS.get_num_threads()`](@ref Jabr.BLAS.get_num_threads), initially 1). `ws` is an optional explicit
workspace (`JuliaBlas3.Workspace{T}` or `Jabr.Zig.Workspace{T}`); without it
a task-local cached one is used. Options accept symbols, characters or
strings (`:L`/`'L'`/`"L"`). Sizes are checked and mismatches throw
`DimensionMismatch`."""

@doc """
    gemm!(C, A, B[, alpha[, beta]]; alpha=1, beta=0, threads=BLAS.get_num_threads(), ws=nothing) -> C

`C = alpha * A * B + beta * C` (GEMM). With `beta == 0`, `C` is overwritten
without being read.
$(_SUGAR_COMMON)
""" gemm!

@doc """
    gemm(A, B[, alpha]; threads=BLAS.get_num_threads(), ws=nothing) -> Matrix

Allocating [`gemm!`](@ref): returns `alpha * A * B` as a `Matrix` (element
types promoted). Use `A * B` for a result in the family of a layout-matrix
factor.
""" gemm

@doc """
    syrk!(C, A[, alpha[, beta]]; uplo=:L, trans=:N, alpha=1, beta=0, threads=BLAS.get_num_threads(), ws=nothing) -> C

Triangle `uplo` of `C = alpha * op(A) * op(A)ᵀ + beta * C` (SYRK), where
`op(A) = A` (`trans=:N`) or `Aᵀ` (`trans=:T`). The other triangle is not
touched. Complex `A` with `trans=:C` throws `ArgumentError`; use
[`herk!`](@ref).
$(_SUGAR_COMMON)
""" syrk!

@doc """
    herk!(C, A[, alpha[, beta]]; uplo=:L, trans=:N, alpha=1, beta=0, threads=BLAS.get_num_threads(), ws=nothing) -> C

Triangle `uplo` of the Hermitian `C = alpha * op(A) * op(A)ᴴ + beta * C`
(HERK) with real `alpha` and `beta`, where `op(A) = A` (`trans=:N`) or `Aᴴ`
(`trans=:C`). The diagonal of `C` is made real.
$(_SUGAR_COMMON)
""" herk!

@doc """
    syr2k!(C, A, B[, alpha[, beta]]; uplo=:L, trans=:N, alpha=1, beta=0, threads=BLAS.get_num_threads(), ws=nothing) -> C

Triangle `uplo` of `C = alpha * op(A) * op(B)ᵀ + alpha * op(B) * op(A)ᵀ + beta * C`
(SYR2K), `op` as in [`syrk!`](@ref).
$(_SUGAR_COMMON)
""" syr2k!

@doc """
    her2k!(C, A, B[, alpha[, beta]]; uplo=:L, trans=:N, alpha=1, beta=0, threads=BLAS.get_num_threads(), ws=nothing) -> C

Triangle `uplo` of the Hermitian
`C = alpha * op(A) * op(B)ᴴ + conj(alpha) * op(B) * op(A)ᴴ + beta * C` (HER2K)
with real `beta`, `op` as in [`herk!`](@ref).
$(_SUGAR_COMMON)
""" her2k!

@doc """
    symm!(C, A, B[, alpha[, beta]]; side=:L, uplo=:L, alpha=1, beta=0, threads=BLAS.get_num_threads(), ws=nothing) -> C

`C = alpha * S * B + beta * C` (`side=:L`) or `alpha * B * S + beta * C`
(`side=:R`), where `S` is the symmetric matrix stored in triangle `uplo` of
the square `A` (SYMM). The other triangle of `A` is never read.
$(_SUGAR_COMMON)
""" symm!

@doc """
    hemm!(C, A, B[, alpha[, beta]]; side=:L, uplo=:L, alpha=1, beta=0, threads=BLAS.get_num_threads(), ws=nothing) -> C

As [`symm!`](@ref) with the Hermitian matrix stored in triangle `uplo` of `A`
(HEMM). The diagonal of `A` is read as real.
$(_SUGAR_COMMON)
""" hemm!

@doc """
    trmm!(A, B[, alpha]; side=:L, uplo=:L, transa=:N, diag=:N, alpha=1, threads=BLAS.get_num_threads(), ws=nothing) -> B

`B = alpha * op(T) * B` (`side=:L`) or `alpha * B * op(T)` (`side=:R`) in
place (TRMM). `T` is the triangle `uplo` of `A` with a unit diagonal when
`diag=:U`, and `op` is selected by `transa` (`:N`, `:T`, `:C`). `A` may also
be a triangular view (`lower(A)`, ...) or a LinearAlgebra triangular wrapper,
which then selects the triangle.
$(_SUGAR_COMMON)
""" trmm!

@doc """
    trsm!(A, B[, alpha]; side=:L, uplo=:L, transa=:N, diag=:N, alpha=1, threads=BLAS.get_num_threads(), ws=nothing) -> B

Solve `op(T) * X = alpha * B` (`side=:L`) or `X * op(T) = alpha * B`
(`side=:R`) in place, overwriting `B` with `X` (TRSM). Options as in
[`trmm!`](@ref). The diagonal is not checked for zeros (BLAS semantics).
$(_SUGAR_COMMON)
""" trsm!

@doc """
    syrk(A[, alpha]; uplo=:L, trans=:N, threads=BLAS.get_num_threads(), ws=nothing) -> Matrix

Allocating [`syrk!`](@ref): returns the full symmetric
`alpha * op(A) * op(A)ᵀ` (the computed triangle is mirrored).
""" syrk

@doc """
    herk(A[, alpha]; uplo=:L, trans=:N, threads=BLAS.get_num_threads(), ws=nothing) -> Matrix

Allocating [`herk!`](@ref): returns the full Hermitian
`alpha * op(A) * op(A)ᴴ`.
""" herk

@doc """
    syr2k(A, B[, alpha]; uplo=:L, trans=:N, threads=BLAS.get_num_threads(), ws=nothing) -> Matrix

Allocating [`syr2k!`](@ref): returns the full symmetric result.
""" syr2k

@doc """
    her2k(A, B[, alpha]; uplo=:L, trans=:N, threads=BLAS.get_num_threads(), ws=nothing) -> Matrix

Allocating [`her2k!`](@ref): returns the full Hermitian result.
""" her2k

@doc """
    symm(A, B[, alpha]; side=:L, uplo=:L, threads=BLAS.get_num_threads(), ws=nothing) -> Matrix

Allocating [`symm!`](@ref): returns `alpha * S * B` (or `alpha * B * S`),
promoting element types.
""" symm

@doc """
    hemm(A, B[, alpha]; side=:L, uplo=:L, threads=BLAS.get_num_threads(), ws=nothing) -> Matrix

Allocating [`hemm!`](@ref).
""" hemm

@doc """
    trmm(A, B[, alpha]; kwargs...) -> X

Allocating [`trmm!`](@ref) on a copy of `B`.
""" trmm

@doc """
    trsm(A, B[, alpha]; kwargs...) -> X

Allocating [`trsm!`](@ref): solves on a copy of `B`.
""" trsm
