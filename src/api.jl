# Ergonomic matrix API on top of the row-major low-level kernels.
#
# Standard Julia matrices and arrays are column-major.  The sugar layer maps
# column-major operations onto the row-major kernels by swapping operands and
# using transposed views/flags, so no data is copied.  A lightweight
# `RowMajorMatrix`/`ColMajorMatrix` wrapper exposes row-major or column-major
# flat buffers as `AbstractMatrix` values with zero-copy storage access.
#
# Supported zero-copy layouts are dense `Matrix`/unit-stride `SubArray` values
# (including padded leading dimensions), `Transpose`/`Adjoint` wrappers where
# the orientation is representable by an `N`/`T`/`C` flag, and
# `RowMajorMatrix`/`ColMajorMatrix`.  Other `AbstractMatrix` types fall back to
# a generic scalar implementation (never silently copying), except the explicit
# `rowmajor`/`colmajor`/`unbox` conversions documented below.

using LinearAlgebra: LinearAlgebra, LowerTriangular, UpperTriangular, Transpose, Adjoint

const _JLB = JuliaBlas3

export gemm!, gemm, syrk!, syrk, syr2k!, syr2k, herk!, herk, her2k!, her2k,
       symm!, symm, hemm!, hemm, trmm!, trmm, trsm!, trsm,
       RowMajorMatrix, ColMajorMatrix, rowmajor, colmajor, unbox

# ---------------------------------------------------------------------------
# Zero-copy row-major / column-major matrix views of flat buffers
# ---------------------------------------------------------------------------

@inline function _storage_len(rows::Int, ld::Int, cols::Int)
    (rows <= 0 || cols <= 0) && return 0
    return Base.checked_add(Base.checked_mul(rows - 1, ld), cols)
end

struct RowMajorMatrix{T,V<:AbstractVector{T}} <: AbstractMatrix{T}
    data::V
    rows::Int
    cols::Int
    ld::Int

    function RowMajorMatrix{T,V}(data::V, rows::Int, cols::Int, ld::Int) where {T,V<:AbstractVector{T}}
        rows >= 0 && cols >= 0 || throw(ArgumentError("matrix dimensions must be non-negative"))
        ld >= 0 || throw(ArgumentError("leading dimension must be non-negative"))
        ld >= cols || throw(DimensionMismatch("ld ($ld) must be >= cols ($cols)"))
        Base.require_one_based_indexing(data)
        need = _storage_len(rows, ld, cols)
        length(data) >= need ||
            throw(DimensionMismatch("RowMajorMatrix buffer has length $(length(data)); need $need"))
        return new{T,V}(data, rows, cols, ld)
    end
end

struct ColMajorMatrix{T,V<:AbstractVector{T}} <: AbstractMatrix{T}
    data::V
    rows::Int
    cols::Int
    ld::Int

    function ColMajorMatrix{T,V}(data::V, rows::Int, cols::Int, ld::Int) where {T,V<:AbstractVector{T}}
        rows >= 0 && cols >= 0 || throw(ArgumentError("matrix dimensions must be non-negative"))
        ld >= 0 || throw(ArgumentError("leading dimension must be non-negative"))
        ld >= rows || throw(DimensionMismatch("ld ($ld) must be >= rows ($rows)"))
        Base.require_one_based_indexing(data)
        need = _storage_len(cols, ld, rows)
        length(data) >= need ||
            throw(DimensionMismatch("ColMajorMatrix buffer has length $(length(data)); need $need"))
        return new{T,V}(data, rows, cols, ld)
    end
end

const _JMat = Union{RowMajorMatrix,ColMajorMatrix}

function RowMajorMatrix(data::AbstractVector{T}, rows::Integer, cols::Integer;
                        ld::Integer=cols) where {T}
    r, c, l = Int(rows), Int(cols), Int(ld)
    return RowMajorMatrix{T,typeof(data)}(data, r, c, l)
end
RowMajorMatrix(::Type{T}, data::AbstractVector, rows::Integer, cols::Integer;
               ld::Integer=cols) where {T} =
    RowMajorMatrix(convert(AbstractVector{T}, data), rows, cols; ld=ld)

function ColMajorMatrix(data::AbstractVector{T}, rows::Integer, cols::Integer;
                        ld::Integer=rows) where {T}
    r, c, l = Int(rows), Int(cols), Int(ld)
    return ColMajorMatrix{T,typeof(data)}(data, r, c, l)
end
ColMajorMatrix(::Type{T}, data::AbstractVector, rows::Integer, cols::Integer;
               ld::Integer=rows) where {T} =
    ColMajorMatrix(convert(AbstractVector{T}, data), rows, cols; ld=ld)

Base.size(A::RowMajorMatrix) = (A.rows, A.cols)
Base.size(A::ColMajorMatrix) = (A.rows, A.cols)
Base.axes(A::RowMajorMatrix) = (Base.OneTo(A.rows), Base.OneTo(A.cols))
Base.axes(A::ColMajorMatrix) = (Base.OneTo(A.rows), Base.OneTo(A.cols))
Base.IndexStyle(::Type{<:RowMajorMatrix}) = IndexCartesian()
Base.IndexStyle(::Type{<:ColMajorMatrix}) = IndexCartesian()
Base.eltype(::Type{<:RowMajorMatrix{T}}) where {T} = T
Base.eltype(::Type{<:ColMajorMatrix{T}}) where {T} = T
Base.parent(A::RowMajorMatrix) = A.data
Base.parent(A::ColMajorMatrix) = A.data
Base.pointer(A::RowMajorMatrix) = pointer(A.data)
Base.pointer(A::ColMajorMatrix) = pointer(A.data)
Base.stride(A::RowMajorMatrix, d::Integer) = d == 1 ? 1 : d == 2 ? A.ld : throw(ArgumentError("dimension out of range"))
Base.stride(A::ColMajorMatrix, d::Integer) = d == 1 ? 1 : d == 2 ? A.ld : throw(ArgumentError("dimension out of range"))
Base.strides(A::RowMajorMatrix) = (A.ld, 1)
Base.strides(A::ColMajorMatrix) = (1, A.ld)
Base.similar(A::RowMajorMatrix, ::Type{T}, dims::Dims) where {T} = Array{T}(undef, dims)
Base.similar(A::ColMajorMatrix, ::Type{T}, dims::Dims) where {T} = Array{T}(undef, dims)

@inline function Base.getindex(A::RowMajorMatrix, i::Int, j::Int)
    @boundscheck checkbounds(A, i, j)
    return @inbounds A.data[(i - 1) * A.ld + j]
end
@inline function Base.setindex!(A::RowMajorMatrix, v, i::Int, j::Int)
    @boundscheck checkbounds(A, i, j)
    @inbounds A.data[(i - 1) * A.ld + j] = v
    return v
end
@inline function Base.getindex(A::ColMajorMatrix, i::Int, j::Int)
    @boundscheck checkbounds(A, i, j)
    return @inbounds A.data[(j - 1) * A.ld + i]
end
@inline function Base.setindex!(A::ColMajorMatrix, v, i::Int, j::Int)
    @boundscheck checkbounds(A, i, j)
    @inbounds A.data[(j - 1) * A.ld + i] = v
    return v
end

function Base.copy(A::RowMajorMatrix{T}) where {T}
    M = Matrix{T}(undef, A.rows, A.cols)
    @inbounds for j in 1:A.cols, i in 1:A.rows
        M[i, j] = A.data[(i - 1) * A.ld + j]
    end
    return M
end
function Base.copy(A::ColMajorMatrix{T}) where {T}
    M = Matrix{T}(undef, A.rows, A.cols)
    @inbounds for j in 1:A.cols, i in 1:A.rows
        M[i, j] = A.data[(j - 1) * A.ld + i]
    end
    return M
end

Base.Matrix(A::RowMajorMatrix) = copy(A)
Base.Matrix(A::ColMajorMatrix) = copy(A)
Base.Array(A::_JMat) = copy(A)

# Zero-copy wrapping of dense column-major Julia arrays/matrices.
function _root_array(A::AbstractArray)
    r = A
    for _ in 1:64
        r isa Array && return r
        p = parent(r)
        p === r && return nothing
        p isa AbstractArray || return nothing
        r = p
    end
    return nothing
end

function _flat_view_array(A::AbstractArray{T}, base_ptr::Ptr{T}, len::Int) where {T}
    len >= 0 || return nothing
    root = _root_array(A)
    root === nothing && return nothing
    root isa Array{T} || return nothing
    rv = vec(root)
    len == 0 && return view(rv, 1:0)
    sizeof(T) == 0 && return nothing
    p0 = UInt(pointer(rv))
    pb = UInt(base_ptr)
    pb >= p0 || return nothing
    diff = pb - p0
    diff % sizeof(T) == 0 || return nothing
    off = Int(diff ÷ sizeof(T))
    (off >= 0 && len <= length(rv) - off) || return nothing
    return (off == 0 && len == length(rv)) ? rv : view(rv, (off + 1):(off + len))
end

function _flat_view_vec(v::AbstractVector{T}, base_ptr::Ptr{T}, len::Int) where {T}
    len >= 0 || return nothing
    v isa StridedVector{T} || return nothing
    stride(v, 1) == 1 || return nothing
    len == 0 && return v
    if v isa Vector{T}
        base_ptr == pointer(v) || return nothing
        return length(v) >= len ? v : nothing
    end
    return _flat_view_array(v, base_ptr, len)
end

function _colmajor_data(A::AbstractMatrix{T}) where {T}
    if A isa ColMajorMatrix
        need = _storage_len(A.cols, A.ld, A.rows)
        buf = _flat_view_vec(A.data, pointer(A.data), need)
        buf === nothing && return nothing
        return (buf, A.rows, A.cols, A.ld)
    end
    Base.require_one_based_indexing(A)
    A isa StridedMatrix{T} || return nothing
    r, c = size(A)
    if r == 0 || c == 0
        root = _root_array(A)
        root === nothing && return nothing
        root isa Array{T} || return nothing
        buf = view(vec(root), 1:0)
        return (buf, r, c, max(r, 1))
    end
    stride(A, 1) == 1 || return nothing
    stride(A, 2) < r && return nothing
    ld = max(stride(A, 2), r)
    need = _storage_len(c, ld, r)
    buf = _flat_view_array(A, pointer(A), need)
    buf === nothing && return nothing
    return (buf, r, c, ld)
end

function colmajor(A::ColMajorMatrix)
    return A
end
function colmajor(A::AbstractMatrix{T}) where {T}
    Base.require_one_based_indexing(A)
    if A isa Transpose || A isa Adjoint
        P = parent(A)
        if (A isa Transpose || T <: Real) && P isa RowMajorMatrix
            rA, cA = size(A)
            P.ld >= rA || throw(DimensionMismatch("ld must be >= rows"))
            need = _storage_len(cA, P.ld, rA)
            buf = need == 0 ? P.data : _flat_view_vec(P.data, pointer(P.data), need)
            buf === nothing && throw(ArgumentError("colmajor: buffer is not a contiguous vector"))
            return ColMajorMatrix{T,typeof(buf)}(buf, rA, cA, P.ld)
        end
        throw(ArgumentError("colmajor: only column-major matrices or transpose/adjoint of a real RowMajorMatrix can be wrapped zero-copy"))
    end
    got = _colmajor_data(A)
    got === nothing && throw(ArgumentError("colmajor: expected a column-major strided matrix (e.g. Matrix or unit-stride SubArray)"))
    buf, r, c, ld = got
    return ColMajorMatrix{T,typeof(buf)}(buf, r, c, ld)
end

function rowmajor(data::AbstractVector{T}, rows::Integer, cols::Integer;
                  ld::Integer=cols) where {T}
    return RowMajorMatrix(data, rows, cols; ld=ld)
end
rowmajor(A::RowMajorMatrix) = A
function rowmajor(A::AbstractMatrix{T}) where {T}
    Base.require_one_based_indexing(A)
    if A isa Transpose || A isa Adjoint
        if !(A isa Transpose || T <: Real)
            throw(ArgumentError("rowmajor: complex adjoint would require conjugation; materialize it first"))
        end
        got = _colmajor_data(parent(A))
        got === nothing && throw(ArgumentError("rowmajor: expected a transpose/adjoint of a column-major matrix"))
        buf, pr, pc, ld = got
        rA, cA = size(A)
        need = _storage_len(rA, ld, cA)
        b2 = need == 0 ? buf : _flat_view_vec(buf, pointer(buf), need)
        b2 === nothing && throw(ArgumentError("rowmajor: buffer is not contiguous"))
        return RowMajorMatrix{T,typeof(b2)}(b2, rA, cA, ld)
    end
    A isa StridedMatrix{T} || throw(ArgumentError("rowmajor: expected a row-major strided matrix or transpose/adjoint of a column-major matrix"))
    r, c = size(A)
    stride(A, 2) == 1 || throw(ArgumentError("rowmajor: matrix is not row-major strided"))
    r > 0 && stride(A, 1) < c && throw(ArgumentError("rowmajor: stride(1) must be >= cols"))
    ld = max(stride(A, 1), c)
    need = _storage_len(r, ld, c)
    buf = _flat_view_array(A, pointer(A), need)
    buf === nothing && throw(ArgumentError("rowmajor: matrix storage is not a dense Array view"))
    return RowMajorMatrix{T,typeof(buf)}(buf, r, c, ld)
end

function RowMajorMatrix(A::AbstractMatrix{T}) where {T}
    return _materialize_rowmajor(A)
end
function ColMajorMatrix(A::AbstractMatrix{T}) where {T}
    M = Matrix{T}(undef, size(A))
    copyto!(M, A)
    return colmajor(M)
end

# Zero-copy array/matrix view back for unpadded wrappers; explicit Array/Matrix
# conversions copy as usual in Julia.
function unbox(A::ColMajorMatrix)
    if !(A.ld == A.rows || A.rows == 0 || A.cols == 0)
        throw(ArgumentError("unbox: padded leading dimension cannot be reshaped without a copy"))
    end
    return reshape(A.data, A.rows, A.cols)
end
function unbox(A::RowMajorMatrix)
    if !(A.ld == A.cols || A.rows == 0 || A.cols == 0)
        throw(ArgumentError("unbox: padded leading dimension cannot be reshaped without a copy"))
    end
    return transpose(reshape(A.data, A.cols, A.rows))
end
unbox(A::AbstractMatrix) = A

# ---------------------------------------------------------------------------
# Row-major operand descriptors
# ---------------------------------------------------------------------------

struct _RMDesc{T,V<:AbstractVector{T}}
    buf::V
    rows::Int
    cols::Int
    ld::Int
    op::Char
end

@inline _mkdesc(buf::AbstractVector{T}, rows::Int, cols::Int, ld::Int, op::Char) where {T} =
    _RMDesc{T,typeof(buf)}(buf, rows, cols, ld, op)

function _materialize_logical(A::AbstractMatrix{T}) where {T}
    r, c = size(A)
    M = Matrix{T}(undef, r, c)
    @inbounds for j in 1:c, i in 1:r
        M[i, j] = A[i, j]
    end
    return M
end

function _materialize_rowmajor(A::AbstractMatrix{T}) where {T}
    r, c = size(A)
    data = Vector{T}(undef, r * c)
    @inbounds for j in 1:c, i in 1:r
        data[(i - 1) * c + j] = A[i, j]
    end
    return RowMajorMatrix(data, r, c; ld=c)
end

function _desc_logical(A::AbstractMatrix{T}) where {T}
    Base.require_one_based_indexing(A)
    r, c = size(A)
    if A isa RowMajorMatrix
        need = _storage_len(A.rows, A.ld, A.cols)
        buf = _flat_view_vec(A.data, pointer(A.data), need)
        buf === nothing && return nothing
        return _mkdesc(buf, A.rows, A.cols, A.ld, 'N')
    elseif A isa ColMajorMatrix
        need = _storage_len(A.cols, A.ld, A.rows)
        buf = _flat_view_vec(A.data, pointer(A.data), need)
        buf === nothing && return nothing
        return _mkdesc(buf, A.cols, A.rows, A.ld, 'T')
    elseif A isa Transpose
        d = _desc_logical(parent(A))
        d === nothing && return nothing
        return _desc_transpose(d)
    elseif A isa Adjoint
        d = _desc_logical(parent(A))
        d === nothing && return nothing
        return _desc_adjoint(d)
    elseif A isa StridedMatrix{T}
        if stride(A, 1) == 1 && (c == 0 || stride(A, 2) >= max(r, 1))
            ld = max(stride(A, 2), r)
            need = _storage_len(c, ld, r)
            buf = _flat_view_array(A, pointer(A), need)
            buf === nothing && return nothing
            return _mkdesc(buf, c, r, ld, 'T')
        elseif stride(A, 2) == 1 && (r == 0 || stride(A, 1) >= max(c, 1))
            ld = max(stride(A, 1), c)
            need = _storage_len(r, ld, c)
            buf = _flat_view_array(A, pointer(A), need)
            buf === nothing && return nothing
            return _mkdesc(buf, r, c, ld, 'N')
        end
    end
    return nothing
end

function _desc_transpose(d::_RMDesc{T}) where {T}
    if d.op == 'N'
        return _mkdesc(d.buf, d.rows, d.cols, d.ld, 'T')
    elseif d.op == 'T'
        return _mkdesc(d.buf, d.rows, d.cols, d.ld, 'N')
    elseif d.op == 'C' && T <: Real
        return _mkdesc(d.buf, d.rows, d.cols, d.ld, 'N')
    end
    return nothing
end

function _desc_adjoint(d::_RMDesc{T}) where {T}
    if T <: Real
        return _desc_transpose(d)
    end
    if d.op == 'N'
        return _mkdesc(d.buf, d.rows, d.cols, d.ld, 'C')
    elseif d.op == 'C'
        return _mkdesc(d.buf, d.rows, d.cols, d.ld, 'N')
    end
    return nothing
end

function _desc_any(A::AbstractMatrix{T}) where {T}
    d = _desc_logical(A)
    d !== nothing && return d
    M = _materialize_rowmajor(A)
    return _desc_logical(M)::_RMDesc{T}
end

function _desc_transpose_any(A::AbstractMatrix{T}) where {T}
    d = _desc_logical(A)
    if d !== nothing
        dt = _desc_transpose(d)
        dt !== nothing && return dt
    end
    M = _materialize_rowmajor(A)
    dm = _desc_logical(M)
    return _desc_transpose(dm)::_RMDesc{T}
end

# Output descriptors: a raw row-major buffer representing the logical matrix C
# directly, or a column-major buffer representing C whose row-major view is Cᵀ.
function _out_rowmajor(C::AbstractMatrix{T}) where {T}
    if C isa RowMajorMatrix
        need = _storage_len(C.rows, C.ld, C.cols)
        buf = _flat_view_vec(C.data, pointer(C.data), need)
        buf === nothing && return nothing
        return (buf, C.ld)
    elseif C isa Transpose || C isa Adjoint
        (C isa Transpose || T <: Real) || return nothing
        got = _colmajor_data(parent(C))
        got === nothing && return nothing
        buf, _, _, ld = got
        r, c = size(C)
        need = _storage_len(r, ld, c)
        b2 = _flat_view_vec(buf, pointer(buf), need)
        b2 === nothing && return nothing
        return (b2, ld)
    elseif C isa StridedMatrix{T}
        stride(C, 2) == 1 || return nothing
        r, c = size(C)
        r == 0 && return nothing
        stride(C, 1) >= max(c, 1) || return nothing
        ld = stride(C, 1)
        need = _storage_len(r, ld, c)
        buf = _flat_view_array(C, pointer(C), need)
        buf === nothing && return nothing
        return (buf, ld)
    end
    return nothing
end

function _out_colmajor(C::AbstractMatrix{T}) where {T}
    if C isa ColMajorMatrix
        need = _storage_len(C.cols, C.ld, C.rows)
        buf = _flat_view_vec(C.data, pointer(C.data), need)
        buf === nothing && return nothing
        return (buf, C.ld)
    elseif C isa Transpose || C isa Adjoint
        (C isa Transpose || T <: Real) || return nothing
        P = parent(C)
        P isa RowMajorMatrix || return nothing
        need = _storage_len(P.rows, P.ld, P.cols)
        buf = _flat_view_vec(P.data, pointer(P.data), need)
        buf === nothing && return nothing
        return (buf, P.ld)
    end
    got = _colmajor_data(C)
    got === nothing && return nothing
    buf, _, _, ld = got
    return (buf, ld)
end

# ---------------------------------------------------------------------------
# Option parsing and default workspace cache
# ---------------------------------------------------------------------------

@inline function _parse_uplo(u)::Symbol
    s = lowercase(string(u))
    s == "l" || s == "lower" ? :L :
    s == "u" || s == "upper" ? :U :
    throw(ArgumentError("uplo must be :L/:U or 'L'/'U'"))
end
@inline function _parse_side(s)::Symbol
    t = lowercase(string(s))
    t == "l" || t == "left" ? :L :
    t == "r" || t == "right" ? :R :
    throw(ArgumentError("side must be :L/:R or 'L'/'R'"))
end
@inline function _parse_diag(d)::Char
    t = lowercase(string(d))
    t == "n" || t == "non_unit" || t == "nonunit" ? 'N' :
    t == "u" || t == "unit" ? 'U' :
    throw(ArgumentError("diag must be :N/:U or 'N'/'U'"))
end
@inline function _parse_trans(t)::Char
    s = uppercase(string(t))
    isempty(s) && throw(ArgumentError("trans must be 'N', 'T', or 'C'"))
    s[1] == 'N' ? 'N' : s[1] == 'T' ? 'T' : s[1] == 'C' ? 'C' :
        throw(ArgumentError("trans must be 'N', 'T', or 'C'"))
end
@inline _uplo_char(u::Symbol) = u === :U ? 'U' : 'L'
@inline _side_char(s::Symbol) = s === :L ? 'L' : 'R'
@inline _swap_uplo(u::Symbol) = u === :L ? :U : :L
@inline _swap_side(s::Symbol) = s === :L ? :R : :L
@inline _proj_real(x::Real) = x
@inline _proj_real(x::Complex) = complex(real(x), zero(real(x)))
@inline _proj_real(x) = (x + conj(x)) / 2

function _sugar_ws(::Type{T}, ws, threads::Integer) where {T}
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    if ws !== nothing
        ws isa _JLB.Workspace{T} ||
            throw(ArgumentError("workspace must be a JuliaBlas3.Workspace{$T}, got $(typeof(ws))"))
        threads <= ws.max_threads ||
            throw(ArgumentError("workspace max_threads=$(ws.max_threads) < requested $threads"))
        return ws
    end
    mt = Int(threads)
    storage = task_local_storage()
    key = (:jabr_workspace, T)
    cur = get(storage, key, nothing)
    if cur === nothing || cur.max_threads < mt
        cur = _JLB.Workspace(T, mt)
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

function _scale_tri_generic!(C::AbstractMatrix{T}, uplo::Symbol, beta; hermitian::Bool=false) where {T}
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

# ---------------------------------------------------------------------------
# GEMM
# ---------------------------------------------------------------------------

function _validate_gemm_sizes(C, A, B)
    m, n = size(C)
    ma, ka = size(A)
    kb, nb = size(B)
    (ma == m && kb == ka && nb == n) ||
        throw(DimensionMismatch("gemm!: C is $(m)×$(n), A is $(ma)×$(ka), B is $(kb)×$(nb)"))
    return m, n, ka
end

function _gemm_generic!(C::AbstractMatrix{T}, A::AbstractMatrix, B::AbstractMatrix,
                        alpha::T, beta::T) where {T}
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

function _gemm_impl!(C::AbstractMatrix{T}, A::AbstractMatrix, B::AbstractMatrix,
                     alpha, beta, threads::Integer, ws) where {T}
    Base.require_one_based_indexing(C, A, B)
    eltype(A) === T && eltype(B) === T ||
        throw(ArgumentError("gemm!: C, A, and B must have the same element type (got $T, $(eltype(A)), $(eltype(B)))"))
    m, n, k = _validate_gemm_sizes(C, A, B)
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    w = _sugar_ws(T, ws, threads)
    a = T(alpha); b = T(beta)
    if m == 0 || n == 0
        return C
    end
    if k == 0 || iszero(a)
        _scale_full_generic!(C, b)
        return C
    end
    out = _out_rowmajor(C)
    if out !== nothing
        buf, ldc = out
        dA = _desc_any(A)
        dB = _desc_any(B)
        _JLB.gemm!(w, buf, ldc, dA.buf, dA.ld, dB.buf, dB.ld, m, n, k, a, b;
                   transa=dA.op, transb=dB.op, threads=threads)
        return C
    end
    out = _out_colmajor(C)
    if out !== nothing
        buf, ldc = out
        # C = A*B  <=>  Cᵀ = Bᵀ*Aᵀ in row-major storage.
        dBt = _desc_transpose_any(B)
        dAt = _desc_transpose_any(A)
        _JLB.gemm!(w, buf, ldc, dBt.buf, dBt.ld, dAt.buf, dAt.ld, n, m, k, a, b;
                   transa=dBt.op, transb=dAt.op, threads=threads)
        return C
    end
    _gemm_generic!(C, A, B, a, b)
    return C
end

function gemm!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix;
               alpha=one(eltype(C)), beta=zero(eltype(C)), threads::Integer=1, ws=nothing)
    return _gemm_impl!(C, A, B, alpha, beta, threads, ws)
end
function gemm!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, alpha::Number;
               beta=zero(eltype(C)), threads::Integer=1, ws=nothing)
    return _gemm_impl!(C, A, B, alpha, beta, threads, ws)
end
function gemm!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, alpha::Number, beta::Number;
               threads::Integer=1, ws=nothing)
    return _gemm_impl!(C, A, B, alpha, beta, threads, ws)
end

function gemm(A::AbstractMatrix, B::AbstractMatrix;
              alpha=one(promote_type(eltype(A), eltype(B))),
              threads::Integer=1, ws=nothing)
    T = promote_type(eltype(A), eltype(B))
    A2 = eltype(A) === T ? A : Matrix{T}(A)
    B2 = eltype(B) === T ? B : Matrix{T}(B)
    C = zeros(T, size(A, 1), size(B, 2))
    _gemm_impl!(C, A2, B2, alpha, zero(T), threads, ws)
    return C
end
function gemm(A::AbstractMatrix, B::AbstractMatrix, alpha::Number;
              threads::Integer=1, ws=nothing)
    T = promote_type(eltype(A), eltype(B))
    A2 = eltype(A) === T ? A : Matrix{T}(A)
    B2 = eltype(B) === T ? B : Matrix{T}(B)
    C = zeros(T, size(A, 1), size(B, 2))
    _gemm_impl!(C, A2, B2, alpha, zero(T), threads, ws)
    return C
end

# ---------------------------------------------------------------------------
# SYRK / HERK / SYR2K / HER2K
# ---------------------------------------------------------------------------

function _validate_rankk(C, A, tr::Char)
    n1, n2 = size(C)
    n1 == n2 || throw(DimensionMismatch("rank-k: C must be square, got $(n1)×$(n2)"))
    n = n1
    ra, ca = size(A)
    if tr == 'N'
        ra == n || throw(DimensionMismatch("rank-k: A must have $n rows for trans='N', got $(ra)×$(ca)"))
        return n, ca
    else
        ca == n || throw(DimensionMismatch("rank-k: A must have $n columns for trans='$tr', got $(ra)×$(ca)"))
        return n, ra
    end
end

function _desc_syrk_operand(A::AbstractMatrix{T}) where {T}
    d = _desc_logical(A)
    if d !== nothing && d.op != 'C'
        return d
    end
    return _desc_logical(_materialize_rowmajor(A))::_RMDesc{T}
end

function _herk_desc(A::AbstractMatrix{T}, row_out::Bool) where {T}
    d = _desc_logical(A)
    if T <: Real
        if d !== nothing && (d.op == 'N' || d.op == 'T')
            return d
        end
        return _desc_logical(_materialize_rowmajor(A))::_RMDesc{T}
    else
        if row_out
            if d !== nothing && (d.op == 'N' || d.op == 'C')
                return d
            end
            return _desc_logical(_materialize_rowmajor(A))::_RMDesc{T}
        else
            if d !== nothing && d.op == 'T'
                return d
            end
            M = _materialize_logical(A)
            return _desc_logical(M)::_RMDesc{T}
        end
    end
end

function _syrk_generic!(C::AbstractMatrix{T}, A::AbstractMatrix, alpha::T, beta::T,
                        uplo::Symbol, tr::Char) where {T}
    n = size(C, 1); k = size(A, 2)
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

function _syrk_impl!(C::AbstractMatrix{T}, A::AbstractMatrix, alpha, beta,
                     uplo, trans, threads::Integer, ws) where {T}
    Base.require_one_based_indexing(C, A)
    eltype(A) === T || throw(ArgumentError("syrk!: C and A must have the same element type (got $T, $(eltype(A)))"))
    u = _parse_uplo(uplo); tr = _parse_trans(trans)
    tr == 'C' && throw(ArgumentError("syrk!: trans must be :N or :T (use herk! for Hermitian updates)"))
    n, k = _validate_rankk(C, A, tr)
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    w = _sugar_ws(T, ws, threads)
    a = T(alpha); b = T(beta)
    n == 0 && return C
    if k == 0 || iszero(a)
        _scale_tri_generic!(C, u, b)
        return C
    end
    out = _out_rowmajor(C)
    row_out = out !== nothing
    if out === nothing
        out = _out_colmajor(C)
    end
    if out !== nothing
        buf, ldc = out
        d = _desc_syrk_operand(A)
        want_t = tr == 'T'
        d_t = d.op == 'T'
        low_tr = (want_t != d_t) ? 'T' : 'N'
        uplo_low = row_out ? u : _swap_uplo(u)
        _JLB.syrk!(w, buf, ldc, d.buf, d.ld, n, k, a, b;
                   uplo=_uplo_char(uplo_low), trans=low_tr, threads=threads)
        return C
    end
    _syrk_generic!(C, A, a, b, u, tr)
    return C
end

function syrk!(C::AbstractMatrix, A::AbstractMatrix;
               uplo=:L, trans=:N, alpha=one(eltype(C)), beta=zero(eltype(C)),
               threads::Integer=1, ws=nothing)
    return _syrk_impl!(C, A, alpha, beta, uplo, trans, threads, ws)
end
function syrk!(C::AbstractMatrix, A::AbstractMatrix, alpha::Number;
               uplo=:L, trans=:N, beta=zero(eltype(C)), threads::Integer=1, ws=nothing)
    return _syrk_impl!(C, A, alpha, beta, uplo, trans, threads, ws)
end
function syrk!(C::AbstractMatrix, A::AbstractMatrix, alpha::Number, beta::Number;
               uplo=:L, trans=:N, threads::Integer=1, ws=nothing)
    return _syrk_impl!(C, A, alpha, beta, uplo, trans, threads, ws)
end

function _herk_generic!(C::AbstractMatrix{T}, A::AbstractMatrix, ar, br,
                        uplo::Symbol, tr::Char) where {T}
    n = size(C, 1); k = tr == 'N' ? size(A, 2) : size(A, 1)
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

function _herk_impl!(C::AbstractMatrix{T}, A::AbstractMatrix, alpha, beta,
                     uplo, trans, threads::Integer, ws) where {T}
    Base.require_one_based_indexing(C, A)
    eltype(A) === T || throw(ArgumentError("herk!: C and A must have the same element type (got $T, $(eltype(A)))"))
    u = _parse_uplo(uplo); trc = _parse_trans(trans)
    (trc == 'N' || trc == 'C' || trc == 'T') ||
        throw(ArgumentError("herk!: trans must be :N, :C, or :T"))
    want_t = trc != 'N'
    tr = want_t ? 'C' : 'N'
    n, k = _validate_rankk(C, A, tr)
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    w = _sugar_ws(T, ws, threads)
    ar = convert(real(T), alpha); br = convert(real(T), beta)
    a = T(ar); b = T(br)
    n == 0 && return C
    if k == 0 || iszero(ar)
        _scale_tri_generic!(C, u, b; hermitian=true)
        return C
    end
    out = _out_rowmajor(C)
    row_out = out !== nothing
    if out === nothing
        out = _out_colmajor(C)
    end
    if out !== nothing
        buf, ldc = out
        d = _herk_desc(A, row_out)
        if T <: Real
            d_t = d.op == 'T'
        elseif row_out
            d_t = d.op == 'C'
        else
            d_t = true
        end
        low_tr = (want_t != d_t) ? 'C' : 'N'
        uplo_low = row_out ? u : _swap_uplo(u)
        _JLB.herk!(w, buf, ldc, d.buf, d.ld, n, k, ar, br;
                   uplo=_uplo_char(uplo_low), trans=low_tr, threads=threads)
        return C
    end
    _herk_generic!(C, A, ar, br, u, tr)
    return C
end

function herk!(C::AbstractMatrix, A::AbstractMatrix;
               uplo=:L, trans=:N, alpha=one(real(eltype(C))), beta=zero(real(eltype(C))),
               threads::Integer=1, ws=nothing)
    return _herk_impl!(C, A, alpha, beta, uplo, trans, threads, ws)
end
function herk!(C::AbstractMatrix, A::AbstractMatrix, alpha::Number;
               uplo=:L, trans=:N, beta=zero(real(eltype(C))), threads::Integer=1, ws=nothing)
    return _herk_impl!(C, A, alpha, beta, uplo, trans, threads, ws)
end
function herk!(C::AbstractMatrix, A::AbstractMatrix, alpha::Number, beta::Number;
               uplo=:L, trans=:N, threads::Integer=1, ws=nothing)
    return _herk_impl!(C, A, alpha, beta, uplo, trans, threads, ws)
end

function _desc_rank2_operand(A::AbstractMatrix{T}, herm::Bool) where {T}
    d = _desc_logical(A)
    if d !== nothing
        if herm
            if T <: Real
                (d.op == 'N' || d.op == 'T' || d.op == 'C') && return d
            else
                (d.op == 'N' || d.op == 'C') && return d
            end
        else
            (d.op == 'N' || d.op == 'T') && return d
        end
    end
    return _desc_logical(_materialize_rowmajor(A))::_RMDesc{T}
end

function _her2k_row_desc(A::AbstractMatrix{T}) where {T}
    d = _desc_logical(A)
    if d !== nothing && (d.op == 'N' || d.op == 'C')
        return d
    end
    return _desc_logical(_materialize_rowmajor(A))::_RMDesc{T}
end

function _her2k_col_desc(A::AbstractMatrix{T}) where {T}
    d = _desc_logical(A)
    if d !== nothing && d.op == 'T'
        return d
    end
    M = _materialize_logical(A)
    return _desc_logical(M)::_RMDesc{T}
end

function _her2k_desc_pair(A::AbstractMatrix{T}, B::AbstractMatrix{T}, row_out::Bool) where {T}
    if T <: Real
        dA = _desc_rank2_operand(A, false)
        dB = _desc_rank2_operand(B, false)
        if dA.op != dB.op
            dA = _desc_logical(_materialize_rowmajor(A))::_RMDesc{T}
            dB = _desc_logical(_materialize_rowmajor(B))::_RMDesc{T}
        end
        return (dA, dB, false)
    elseif row_out
        dA = _her2k_row_desc(A)
        dB = _her2k_row_desc(B)
        if dA.op != dB.op
            dA = _desc_logical(_materialize_rowmajor(A))::_RMDesc{T}
            dB = _desc_logical(_materialize_rowmajor(B))::_RMDesc{T}
        end
        return (dA, dB, false)
    else
        return (_her2k_col_desc(A), _her2k_col_desc(B), true)
    end
end

function _align_rank2(A::AbstractMatrix{T}, B::AbstractMatrix{T}, herm::Bool) where {T}
    dA = _desc_rank2_operand(A, herm)
    dB = _desc_rank2_operand(B, herm)
    if dA.op != dB.op
        dA = _desc_logical(_materialize_rowmajor(A))::_RMDesc{T}
        dB = _desc_logical(_materialize_rowmajor(B))::_RMDesc{T}
    end
    return dA, dB
end

function _syr2k_generic!(C::AbstractMatrix{T}, A::AbstractMatrix, B::AbstractMatrix,
                         alpha::T, beta::T, uplo::Symbol, tr::Char) where {T}
    n = size(C, 1); k = tr == 'N' ? size(A, 2) : size(A, 1)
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

function _syr2k_impl!(C::AbstractMatrix{T}, A::AbstractMatrix, B::AbstractMatrix,
                      alpha, beta, uplo, trans, threads::Integer, ws) where {T}
    Base.require_one_based_indexing(C, A, B)
    eltype(A) === T && eltype(B) === T ||
        throw(ArgumentError("syr2k!: C, A, B must have the same element type"))
    u = _parse_uplo(uplo); tr = _parse_trans(trans)
    tr == 'C' && throw(ArgumentError("syr2k!: trans must be :N or :T"))
    n, k = _validate_rankk(C, A, tr)
    size(B) == size(A) || throw(DimensionMismatch("syr2k!: A is $(size(A)), B is $(size(B)); sizes must match"))
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    w = _sugar_ws(T, ws, threads)
    a = T(alpha); b = T(beta)
    n == 0 && return C
    if k == 0 || iszero(a)
        _scale_tri_generic!(C, u, b)
        return C
    end
    out = _out_rowmajor(C)
    row_out = out !== nothing
    if out === nothing
        out = _out_colmajor(C)
    end
    if out !== nothing
        buf, ldc = out
        dA, dB = _align_rank2(A, B, false)
        want_t = tr == 'T'
        d_t = dA.op == 'T'
        low_tr = (want_t != d_t) ? 'T' : 'N'
        uplo_low = row_out ? u : _swap_uplo(u)
        _JLB.syr2k!(w, buf, ldc, dA.buf, dA.ld, dB.buf, dB.ld, n, k, a, b;
                    uplo=_uplo_char(uplo_low), trans=low_tr, threads=threads)
        return C
    end
    _syr2k_generic!(C, A, B, a, b, u, tr)
    return C
end

function syr2k!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix;
                uplo=:L, trans=:N, alpha=one(eltype(C)), beta=zero(eltype(C)),
                threads::Integer=1, ws=nothing)
    return _syr2k_impl!(C, A, B, alpha, beta, uplo, trans, threads, ws)
end
function syr2k!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, alpha::Number;
                uplo=:L, trans=:N, beta=zero(eltype(C)), threads::Integer=1, ws=nothing)
    return _syr2k_impl!(C, A, B, alpha, beta, uplo, trans, threads, ws)
end
function syr2k!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, alpha::Number, beta::Number;
                uplo=:L, trans=:N, threads::Integer=1, ws=nothing)
    return _syr2k_impl!(C, A, B, alpha, beta, uplo, trans, threads, ws)
end

function _her2k_generic!(C::AbstractMatrix{T}, A::AbstractMatrix, B::AbstractMatrix,
                         alpha::T, br, uplo::Symbol, trc::Char) where {T}
    n = size(C, 1); k = trc == 'N' ? size(A, 2) : size(A, 1)
    upper = uplo === :U
    ca = conj(alpha)
    @inbounds for j in 1:n, i in 1:n
        if (upper && i > j) || (!upper && i < j)
            continue
        end
        s1 = zero(T); s2 = zero(T)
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

function _her2k_impl!(C::AbstractMatrix{T}, A::AbstractMatrix, B::AbstractMatrix,
                      alpha, beta, uplo, trans, threads::Integer, ws) where {T}
    Base.require_one_based_indexing(C, A, B)
    eltype(A) === T && eltype(B) === T ||
        throw(ArgumentError("her2k!: C, A, B must have the same element type"))
    u = _parse_uplo(uplo); trc = _parse_trans(trans)
    (trc == 'N' || trc == 'C' || trc == 'T') ||
        throw(ArgumentError("her2k!: trans must be :N, :C, or :T"))
    tr = trc == 'N' ? 'N' : 'C'
    n, k = _validate_rankk(C, A, tr)
    size(B) == size(A) || throw(DimensionMismatch("her2k!: A is $(size(A)), B is $(size(B)); sizes must match"))
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    w = _sugar_ws(T, ws, threads)
    a = T(alpha); br = convert(real(T), beta)
    n == 0 && return C
    if k == 0 || iszero(a)
        _scale_tri_generic!(C, u, T(br); hermitian=true)
        return C
    end
    out = _out_rowmajor(C)
    row_out = out !== nothing
    if out === nothing
        out = _out_colmajor(C)
    end
    if out !== nothing
        buf, ldc = out
        dA, dB, swapped = _her2k_desc_pair(A, B, row_out)
        want_t = trc != 'N'
        if T <: Real
            d_t = dA.op == 'T'
            low_tr = (want_t != d_t) ? 'C' : 'N'
        elseif row_out
            d_t = dA.op == 'C'
            low_tr = (want_t != d_t) ? 'C' : 'N'
        else
            low_tr = want_t ? 'N' : 'C'
        end
        uplo_low = row_out ? u : _swap_uplo(u)
        d1 = swapped ? dB : dA
        d2 = swapped ? dA : dB
        _JLB.her2k!(w, buf, ldc, d1.buf, d1.ld, d2.buf, d2.ld, n, k, a, br;
                    uplo=_uplo_char(uplo_low), trans=low_tr, threads=threads)
        return C
    end
    _her2k_generic!(C, A, B, a, br, u, trc)
    return C
end

function her2k!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix;
                uplo=:L, trans=:N, alpha=one(eltype(C)), beta=zero(real(eltype(C))),
                threads::Integer=1, ws=nothing)
    return _her2k_impl!(C, A, B, alpha, beta, uplo, trans, threads, ws)
end
function her2k!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, alpha::Number;
                uplo=:L, trans=:N, beta=zero(real(eltype(C))), threads::Integer=1, ws=nothing)
    return _her2k_impl!(C, A, B, alpha, beta, uplo, trans, threads, ws)
end
function her2k!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, alpha::Number, beta::Number;
                uplo=:L, trans=:N, threads::Integer=1, ws=nothing)
    return _her2k_impl!(C, A, B, alpha, beta, uplo, trans, threads, ws)
end

# ---------------------------------------------------------------------------
# SYMM / HEMM
# ---------------------------------------------------------------------------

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

function _symm_generic!(herm::Bool, C::AbstractMatrix{T}, A::AbstractMatrix,
                        B::AbstractMatrix, alpha::T, beta::T,
                        side::Symbol, uplo::Symbol) where {T}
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

function _symm_fast!(herm::Bool, C::AbstractMatrix{T}, A::AbstractMatrix,
                     B::AbstractMatrix, alpha::T, beta::T, side::Symbol,
                     uplo::Symbol, threads::Integer, w) where {T}
    out = _out_rowmajor(C)
    if out !== nothing
        dA = _desc_logical(A); dB = _desc_logical(B)
        if dA !== nothing && dA.op == 'N' && dB !== nothing && dB.op == 'N'
            buf, ldc = out
            if herm
                _JLB.hemm!(w, buf, ldc, dA.buf, dA.ld, dB.buf, dB.ld,
                           size(C, 1), size(C, 2), alpha, beta;
                           side=_side_char(side), uplo=_uplo_char(uplo), threads=threads)
            else
                _JLB.symm!(w, buf, ldc, dA.buf, dA.ld, dB.buf, dB.ld,
                           size(C, 1), size(C, 2), alpha, beta;
                           side=_side_char(side), uplo=_uplo_char(uplo), threads=threads)
            end
            return true
        end
    end
    out = _out_colmajor(C)
    if out !== nothing
        gotA = _colmajor_data(A)
        dB = _desc_logical(B)
        dBt = dB === nothing ? nothing : _desc_transpose(dB)
        if gotA !== nothing && dBt !== nothing && dBt.op == 'N'
            buf, ldc = out
            Abuf, _, _, lda = gotA
            m, n = size(C)
            side_low = _side_char(_swap_side(side))
            uplo_low = _uplo_char(_swap_uplo(uplo))
            if herm
                _JLB.hemm!(w, buf, ldc, Abuf, lda, dBt.buf, dBt.ld, n, m, alpha, beta;
                           side=side_low, uplo=uplo_low, threads=threads)
            else
                _JLB.symm!(w, buf, ldc, Abuf, lda, dBt.buf, dBt.ld, n, m, alpha, beta;
                           side=side_low, uplo=uplo_low, threads=threads)
            end
            return true
        end
    end
    return false
end

function _symm_impl!(herm::Bool, C::AbstractMatrix{T}, A::AbstractMatrix, B::AbstractMatrix,
                     alpha, beta, side, uplo, threads::Integer, ws) where {T}
    Base.require_one_based_indexing(C, A, B)
    eltype(A) === T && eltype(B) === T ||
        throw(ArgumentError("$(herm ? "hemm!" : "symm!"): C, A, B must have the same element type"))
    sd = _parse_side(side); u = _parse_uplo(uplo)
    m, n = size(C)
    size(B) == (m, n) ||
        throw(DimensionMismatch("$(herm ? "hemm!" : "symm!"): B must have size $(m)×$(n), got $(size(B))"))
    ad = sd === :L ? m : n
    size(A) == (ad, ad) ||
        throw(DimensionMismatch("$(herm ? "hemm!" : "symm!"): A must be $(ad)×$(ad), got $(size(A))"))
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    w = _sugar_ws(T, ws, threads)
    a = T(alpha); b = T(beta)
    if m == 0 || n == 0
        return C
    end
    if iszero(a)
        _scale_full_generic!(C, b)
        return C
    end
    _symm_fast!(herm, C, A, B, a, b, sd, u, threads, w) && return C
    _symm_generic!(herm, C, A, B, a, b, sd, u)
    return C
end

function symm!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix;
               side=:L, uplo=:L, alpha=one(eltype(C)), beta=zero(eltype(C)),
               threads::Integer=1, ws=nothing)
    return _symm_impl!(false, C, A, B, alpha, beta, side, uplo, threads, ws)
end
function symm!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, alpha::Number;
               side=:L, uplo=:L, beta=zero(eltype(C)), threads::Integer=1, ws=nothing)
    return _symm_impl!(false, C, A, B, alpha, beta, side, uplo, threads, ws)
end
function symm!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, alpha::Number, beta::Number;
               side=:L, uplo=:L, threads::Integer=1, ws=nothing)
    return _symm_impl!(false, C, A, B, alpha, beta, side, uplo, threads, ws)
end

function hemm!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix;
               side=:L, uplo=:L, alpha=one(eltype(C)), beta=zero(eltype(C)),
               threads::Integer=1, ws=nothing)
    return _symm_impl!(true, C, A, B, alpha, beta, side, uplo, threads, ws)
end
function hemm!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, alpha::Number;
               side=:L, uplo=:L, beta=zero(eltype(C)), threads::Integer=1, ws=nothing)
    return _symm_impl!(true, C, A, B, alpha, beta, side, uplo, threads, ws)
end
function hemm!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, alpha::Number, beta::Number;
               side=:L, uplo=:L, threads::Integer=1, ws=nothing)
    return _symm_impl!(true, C, A, B, alpha, beta, side, uplo, threads, ws)
end

# ---------------------------------------------------------------------------
# TRMM / TRSM
# ---------------------------------------------------------------------------

@inline function _compose_trans(a::Char, b::Char)::Char
    tr_a = a != 'N'; cj_a = a == 'C'
    tr_b = b != 'N'; cj_b = b == 'C'
    tr = xor(tr_a, tr_b); cj = xor(cj_a, cj_b)
    tr && cj && return 'C'
    tr && return 'T'
    cj && return 'J'
    return 'N'
end
@inline _flip_uplo(u::Symbol) = u === :L ? :U : :L

# Represent a triangular matrix/wrapper as (raw, stored_uplo, trans):
#   logical matrix = op_trans(triangular(raw, stored_uplo))
function _tri_expr(A, sel::Symbol)
    if A isa LowerTriangular
        return _tri_expr(parent(A), :L)
    elseif A isa UpperTriangular
        return _tri_expr(parent(A), :U)
    elseif A isa Transpose
        raw, u, t = _tri_expr(parent(A), _flip_uplo(sel))
        return (raw, u, _compose_trans('T', t))
    elseif A isa Adjoint
        raw, u, t = _tri_expr(parent(A), _flip_uplo(sel))
        return (raw, u, _compose_trans('C', t))
    else
        return (A, sel, 'N')
    end
end

function _tri_dense(::Type{T}, raw::AbstractMatrix, uplo::Symbol, tr::Char,
                    unit::Bool) where {T}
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

function _trmm_generic!(A::AbstractMatrix, B::AbstractMatrix, m::Int, n::Int,
                        alpha, side::Symbol, uplo::Symbol, tr::Char, diag::Char)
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

function _trsm_generic!(A::AbstractMatrix, B::AbstractMatrix, m::Int, n::Int,
                        alpha, side::Symbol, uplo::Symbol, tr::Char, diag::Char)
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

function _tri_fast!(is_trmm::Bool, raw::AbstractMatrix, B::AbstractMatrix,
                    m::Int, n::Int, alpha, side::Symbol, uplo::Symbol,
                    tr::Char, diag::Char, threads::Integer, w)
    (tr == 'J') && return false
    # Row-major path: raw row-major matrix + row-major B.
    dB = _desc_logical(B)
    if dB !== nothing && dB.op == 'N'
        dA = _desc_logical(raw)
        if dA !== nothing && dA.op == 'N'
            if is_trmm
                _JLB.trmm!(w, dA.buf, dA.ld, dB.buf, dB.ld, m, n, alpha;
                           side=_side_char(side), uplo=_uplo_char(uplo),
                           transa=tr, diag=diag, threads=threads)
            else
                _JLB.trsm!(w, dA.buf, dA.ld, dB.buf, dB.ld, m, n, alpha;
                           side=_side_char(side), uplo=_uplo_char(uplo),
                           transa=tr, diag=diag, threads=threads)
            end
            return true
        end
    end
    # Column-major path: transpose the equation and operate on Bᵀ.
    gotB = _colmajor_data(B)
    gotA = _colmajor_data(raw)
    if gotB !== nothing && gotA !== nothing
        Bbuf, _, _, ldb = gotB
        Abuf, _, _, lda = gotA
        side_low = _side_char(_swap_side(side))
        uplo_low = _uplo_char(_flip_uplo(uplo))
        if is_trmm
            _JLB.trmm!(w, Abuf, lda, Bbuf, ldb, n, m, alpha;
                       side=side_low, uplo=uplo_low, transa=tr,
                       diag=diag, threads=threads)
        else
            _JLB.trsm!(w, Abuf, lda, Bbuf, ldb, n, m, alpha;
                       side=side_low, uplo=uplo_low, transa=tr,
                       diag=diag, threads=threads)
        end
        return true
    end
    return false
end

function _trmm_impl!(A::AbstractMatrix, B::AbstractMatrix, alpha,
                     side, uplo, transa, diag, threads::Integer, ws)
    Base.require_one_based_indexing(A, B)
    T = eltype(B)
    eltype(A) === T || throw(ArgumentError("trmm!: A and B must have the same element type"))
    sd = _parse_side(side); u = _parse_uplo(uplo)
    tra = _parse_trans(transa); dg = _parse_diag(diag)
    m, n = size(B)
    ad = sd === :L ? m : n
    size(A) == (ad, ad) ||
        throw(DimensionMismatch("trmm!: A must be $(ad)×$(ad), got $(size(A))"))
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    w = _sugar_ws(T, ws, threads)
    a = T(alpha)
    (m == 0 || n == 0) && return B
    if iszero(a)
        _scale_full_generic!(B, zero(T))
        return B
    end
    raw, uplo_stored, tr_wrapped = _tri_expr(A, u)
    size(raw) == (ad, ad) ||
        throw(DimensionMismatch("trmm!: A must be $(ad)×$(ad), got $(size(raw))"))
    tr = _compose_trans(tra, tr_wrapped)
    _tri_fast!(true, raw, B, m, n, a, sd, uplo_stored, tr, dg, threads, w) && return B
    _trmm_generic!(raw, B, m, n, a, sd, uplo_stored, tr, dg)
    return B
end

function _trsm_impl!(A::AbstractMatrix, B::AbstractMatrix, alpha,
                     side, uplo, transa, diag, threads::Integer, ws)
    Base.require_one_based_indexing(A, B)
    T = eltype(B)
    eltype(A) === T || throw(ArgumentError("trsm!: A and B must have the same element type"))
    sd = _parse_side(side); u = _parse_uplo(uplo)
    tra = _parse_trans(transa); dg = _parse_diag(diag)
    m, n = size(B)
    ad = sd === :L ? m : n
    size(A) == (ad, ad) ||
        throw(DimensionMismatch("trsm!: A must be $(ad)×$(ad), got $(size(A))"))
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    w = _sugar_ws(T, ws, threads)
    a = T(alpha)
    (m == 0 || n == 0) && return B
    if iszero(a)
        _scale_full_generic!(B, zero(T))
        return B
    end
    raw, uplo_stored, tr_wrapped = _tri_expr(A, u)
    size(raw) == (ad, ad) ||
        throw(DimensionMismatch("trsm!: A must be $(ad)×$(ad), got $(size(raw))"))
    tr = _compose_trans(tra, tr_wrapped)
    _tri_fast!(false, raw, B, m, n, a, sd, uplo_stored, tr, dg, threads, w) && return B
    _trsm_generic!(raw, B, m, n, a, sd, uplo_stored, tr, dg)
    return B
end

function trmm!(A::AbstractMatrix, B::AbstractMatrix;
               side=:L, uplo=:L, transa=:N, diag=:N, alpha=one(eltype(B)),
               threads::Integer=1, ws=nothing)
    return _trmm_impl!(A, B, alpha, side, uplo, transa, diag, threads, ws)
end
function trmm!(A::AbstractMatrix, B::AbstractMatrix, alpha::Number;
               side=:L, uplo=:L, transa=:N, diag=:N,
               threads::Integer=1, ws=nothing)
    return _trmm_impl!(A, B, alpha, side, uplo, transa, diag, threads, ws)
end

function trsm!(A::AbstractMatrix, B::AbstractMatrix;
               side=:L, uplo=:L, transa=:N, diag=:N, alpha=one(eltype(B)),
               threads::Integer=1, ws=nothing)
    return _trsm_impl!(A, B, alpha, side, uplo, transa, diag, threads, ws)
end
function trsm!(A::AbstractMatrix, B::AbstractMatrix, alpha::Number;
               side=:L, uplo=:L, transa=:N, diag=:N,
               threads::Integer=1, ws=nothing)
    return _trsm_impl!(A, B, alpha, side, uplo, transa, diag, threads, ws)
end

# ---------------------------------------------------------------------------
# Non-mutating convenience wrappers
# ---------------------------------------------------------------------------

function syrk(A::AbstractMatrix, alpha=one(eltype(A));
              uplo=:L, trans=:N, threads::Integer=1, ws=nothing)
    T = eltype(A)
    u = _parse_uplo(uplo); tr = _parse_trans(trans)
    n = tr == 'N' ? size(A, 1) : size(A, 2)
    C = zeros(T, n, n)
    syrk!(C, A, T(alpha), zero(T); uplo=u, trans=tr, threads=threads, ws=ws)
    _mirror_tri!(C, u, false)
    return C
end

function herk(A::AbstractMatrix, alpha=one(real(eltype(A)));
              uplo=:L, trans=:N, threads::Integer=1, ws=nothing)
    T = eltype(A)
    u = _parse_uplo(uplo); trc = _parse_trans(trans)
    tr = trc == 'N' ? 'N' : 'C'
    n = tr == 'N' ? size(A, 1) : size(A, 2)
    C = zeros(T, n, n)
    herk!(C, A, convert(real(T), alpha), zero(real(T)); uplo=u, trans=trans, threads=threads, ws=ws)
    _mirror_tri!(C, u, true)
    return C
end

function syr2k(A::AbstractMatrix, B::AbstractMatrix, alpha=one(eltype(A));
               uplo=:L, trans=:N, threads::Integer=1, ws=nothing)
    T = eltype(A)
    u = _parse_uplo(uplo); tr = _parse_trans(trans)
    n = tr == 'N' ? size(A, 1) : size(A, 2)
    C = zeros(T, n, n)
    syr2k!(C, A, B, T(alpha), zero(T); uplo=u, trans=tr, threads=threads, ws=ws)
    _mirror_tri!(C, u, false)
    return C
end

function her2k(A::AbstractMatrix, B::AbstractMatrix, alpha=one(eltype(A));
               uplo=:L, trans=:N, threads::Integer=1, ws=nothing)
    T = eltype(A)
    u = _parse_uplo(uplo); trc = _parse_trans(trans)
    tr = trc == 'N' ? 'N' : 'C'
    n = tr == 'N' ? size(A, 1) : size(A, 2)
    C = zeros(T, n, n)
    her2k!(C, A, B, T(alpha), zero(real(T)); uplo=u, trans=trans, threads=threads, ws=ws)
    _mirror_tri!(C, u, true)
    return C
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

function symm(A::AbstractMatrix, B::AbstractMatrix, alpha=one(eltype(B));
              side=:L, uplo=:L, threads::Integer=1, ws=nothing)
    T = promote_type(eltype(A), eltype(B))
    A2 = eltype(A) === T ? A : Matrix{T}(A)
    B2 = eltype(B) === T ? B : Matrix{T}(B)
    C = zeros(T, size(B, 1), size(B, 2))
    symm!(C, A2, B2, T(alpha), zero(T); side=side, uplo=uplo, threads=threads, ws=ws)
    return C
end

function hemm(A::AbstractMatrix, B::AbstractMatrix, alpha=one(eltype(B));
              side=:L, uplo=:L, threads::Integer=1, ws=nothing)
    T = promote_type(eltype(A), eltype(B))
    A2 = eltype(A) === T ? A : Matrix{T}(A)
    B2 = eltype(B) === T ? B : Matrix{T}(B)
    C = zeros(T, size(B, 1), size(B, 2))
    hemm!(C, A2, B2, T(alpha), zero(T); side=side, uplo=uplo, threads=threads, ws=ws)
    return C
end

function trmm(A::AbstractMatrix, B::AbstractMatrix, alpha=one(eltype(B));
              kwargs...)
    X = copy(B)
    return trmm!(A, X, alpha; kwargs...)
end

function trsm(A::AbstractMatrix, B::AbstractMatrix, alpha=one(eltype(B));
              kwargs...)
    X = copy(B)
    return trsm!(A, X, alpha; kwargs...)
end

# ---------------------------------------------------------------------------
# LinearAlgebra integration for the zero-copy matrix wrappers
# ---------------------------------------------------------------------------

function LinearAlgebra.mul!(C::_JMat, A::AbstractMatrix, B::AbstractMatrix,
                            alpha::Number, beta::Number)
    return gemm!(C, A, B, alpha, beta)
end

function LinearAlgebra.lmul!(A::_JMat, B::AbstractMatrix)
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("lmul!: A must be square, got $(size(A))"))
    size(B, 1) == size(A, 1) ||
        throw(DimensionMismatch("lmul!: A is $(size(A)), B is $(size(B))"))
    tmp = copy(B)
    gemm!(B, A, tmp, one(eltype(B)), zero(eltype(B)))
    return B
end

function LinearAlgebra.rmul!(A::AbstractMatrix, B::_JMat)
    size(B, 1) == size(B, 2) ||
        throw(DimensionMismatch("rmul!: B must be square, got $(size(B))"))
    size(A, 2) == size(B, 1) ||
        throw(DimensionMismatch("rmul!: A is $(size(A)), B is $(size(B))"))
    tmp = copy(A)
    gemm!(A, tmp, B, one(eltype(A)), zero(eltype(A)))
    return A
end

const _TriJMat = Union{LowerTriangular{<:Any,<:_JMat},UpperTriangular{<:Any,<:_JMat}}

function LinearAlgebra.ldiv!(T::_TriJMat, B::AbstractMatrix)
    trsm!(T, B; side=:L)
    return B
end

function LinearAlgebra.rdiv!(A::AbstractMatrix, T::_TriJMat)
    trsm!(T, A; side=:R)
    return A
end
