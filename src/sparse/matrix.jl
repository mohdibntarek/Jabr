# A minimal, self-contained compressed-sparse-column matrix type.
export SparseMatrixCSC
#
# This avoids a hard dependency on SparseArrays/SuiteSparse. The type is
# generic in the element type `T` so that arbitrary number types
# (Float32/Float64/DoubleFloats/Rational/etc.) are supported.
#
# Invariant: within each column, `rowval` is sorted in ascending order.

struct SparseMatrixCSC{T} <: AbstractMatrix{T}
    m::Int
    n::Int
    dense::Bool            # true: `nzval` is dense (full or packed-triangular)
    triangular::Symbol     # :full, :lower, :upper (only meaningful when dense)
    colptr::Vector{Int}    # length n+1, 1-based column pointers (empty when dense)
    rowval::Vector{Int}    # length nnz, 1-based row indices, sorted per column (empty when dense)
    nzval::Vector{T}       # length nnz (sparse), m·n (:full), or n(n+1)/2 (:lower/:upper)

    function SparseMatrixCSC{T}(
        m::Int, n::Int, colptr::Vector{Int}, rowval::Vector{Int}, nzval::Vector{T}
    ) where {T}
        (m >= 0 && n >= 0) ||
            throw(ArgumentError("SparseMatrixCSC: negative dimensions ($m, $n)"))
        length(colptr) == n + 1 || throw(
            ArgumentError("SparseMatrixCSC: colptr must have length n + 1 = $(n + 1)")
        )
        length(rowval) == length(nzval) ||
            throw(ArgumentError("SparseMatrixCSC: rowval and nzval lengths differ"))
        (colptr[1] == 1 && colptr[end] == length(rowval) + 1) || throw(
            ArgumentError(
                "SparseMatrixCSC: colptr must start at 1 and end at length(rowval) + 1"
            ),
        )
        @inbounds for j in 1:n
            colptr[j] <= colptr[j + 1] ||
                throw(ArgumentError("SparseMatrixCSC: colptr must be nondecreasing"))
        end
        @inbounds for r in rowval
            1 <= r <= m ||
                throw(ArgumentError("SparseMatrixCSC: row index $r out of range 1:$m"))
        end
        # The raw constructor only accepts canonical CSC (strictly increasing
        # rows per column): nothing is sorted or summed implicitly. Use
        # `Jabr.canonicalize` to sort rows and sum duplicates explicitly; only
        # the triplet constructor `SparseMatrixCSC(I, J, V, m, n)` sums repeated
        # entries itself.
        @inbounds for j in 1:n
            for p in (colptr[j] + 1):(colptr[j + 1] - 1)
                r0 = rowval[p - 1]
                r1 = rowval[p]
                r1 > r0 && continue
                what = r1 == r0 ? "duplicate entry at row $r1" : "unsorted row indices"
                throw(
                    ArgumentError(
                        "SparseMatrixCSC: $what in column $j; the raw CSC constructor " *
                        "requires strictly increasing row indices per column. Use " *
                        "`Jabr.canonicalize(m, n, colptr, rowval, nzval)` to sort the " *
                        "rows and sum duplicates (or the triplet constructor " *
                        "`SparseMatrixCSC(I, J, V, m, n)`).",
                    ),
                )
            end
        end
        return new{T}(m, n, false, :full, colptr, rowval, nzval)
    end

    # Trusted full-pattern CSC (caller guarantees sorted strictly-increasing
    # rows per column): skip the O(nnz) sorted-column validation for freshly
    # built full-pattern wrappers (e.g. dense Matrix → CSC fast path).
    function SparseMatrixCSC{T}(
        m::Int,
        n::Int,
        colptr::Vector{Int},
        rowval::Vector{Int},
        nzval::Vector{T},
        ::Val{:trusted_sorted},
    ) where {T}
        @assert m >= 0 && n >= 0
        @assert length(colptr) == n + 1
        @assert length(rowval) == length(nzval)
        @assert colptr[1] == 1 && colptr[end] == length(rowval) + 1
        return new{T}(m, n, false, :full, colptr, rowval, nzval)
    end

    # Dense-backed representation: `nzval` holds the dense values (full column-major
    # `:full`, or the packed lower/upper triangle `:lower`/`:upper`); `colptr`/
    # `rowval` are empty. Operations dispatch on `dense`/`triangular`.
    function SparseMatrixCSC{T}(tri::Symbol, m::Int, n::Int, nzval::Vector{T}) where {T}
        (m >= 0 && n >= 0) ||
            throw(ArgumentError("SparseMatrixCSC: negative dimensions ($m, $n)"))
        tri in (:full, :lower, :upper) || throw(ArgumentError("unknown triangle :$tri"))
        # The packed-triangle layouts (and their `_lower_packed`/`_upper_packed`
        # offsets) describe a tall or square matrix only.
        tri === :full ||
            m >= n ||
            throw(
                ArgumentError(
                    "SparseMatrixCSC: a packed :$tri triangle needs m >= n; got $m×$n"
                ),
            )
        want = if tri === :full
            m * n
        elseif tri === :lower
            n * (2m - n + 1) ÷ 2
        else
            n * (n + 1) ÷ 2
        end
        length(nzval) == want || throw(
            ArgumentError(
                "SparseMatrixCSC: a $m×$n :$tri matrix stores $want values; got " *
                "$(length(nzval))",
            ),
        )
        return new{T}(m, n, true, tri, Int[], Int[], nzval)
    end
end

# Wrap a dense matrix as a dense-backed `SparseMatrixCSC` (no iszero scan).
function _dense_csc(A::AbstractMatrix{T}) where {T}
    return SparseMatrixCSC{T}(:full, size(A, 1), size(A, 2), vec(collect(A)))
end

# A dense-backed matrix stores no CSC arrays (`colptr`/`rowval` are empty):
# structural (pattern-walking) kernels run on its CSC copy, which costs O(mn)
# like the dense data itself.
_csc_form(A::SparseMatrixCSC) = A.dense ? SparseMatrixCSC(Matrix(A)) : A

# Packed lower/upper-triangular column-major indices (LAPACK `tp` layout). The
# lower-triangular pack is rectangular (m rows, n columns; column j has the m-j+1
# rows j..m), so the offset formula needs both `m` and `n`; the upper pack is
# always the top n×n triangle (column j has rows 1..j) and needs no row count.
@inline _lower_packed(m::Int, n::Int, i::Int, j::Int) =
    (j - 1) * (2m - j + 2) ÷ 2 + (i - j) + 1
@inline _upper_packed(i::Int, j::Int) = (j - 1) * j ÷ 2 + i

"""
    SparseMatrixCSC(m, n, colptr, rowval, nzval)

Zero-copy raw CSC constructor: validates and wraps the caller's arrays as-is
(the matrix aliases `colptr`, `rowval` and `nzval`; mutating them afterwards
mutates the matrix). The input must already be canonical — `colptr` of length
`n + 1` starting at 1 and nondecreasing, row indices in `1:m` and strictly
increasing within each column. Unsorted or duplicate row indices throw an
`ArgumentError`; use [`Jabr.canonicalize`](@ref canonicalize) to sort rows and
sum duplicates explicitly, or the triplet constructor
`SparseMatrixCSC(I, J, V, m, n)`. Nothing is converted: the arrays must be a
`Vector{Int}`, `Vector{Int}` and `Vector{T}`.
"""
function SparseMatrixCSC(
    m::Int, n::Int, colptr::Vector{Int}, rowval::Vector{Int}, nzval::Vector{T}
) where {T}
    return SparseMatrixCSC{T}(m, n, colptr, rowval, nzval)
end

# Any other argument types (e.g. `Int32` index vectors, views, ranges) cannot
# be wrapped without a copy: say so instead of a bare `MethodError`.
function SparseMatrixCSC(
    m::Integer,
    n::Integer,
    colptr::AbstractVector{<:Integer},
    rowval::AbstractVector{<:Integer},
    nzval::AbstractVector,
)
    return throw(
        ArgumentError(
            "SparseMatrixCSC(m, n, colptr, rowval, nzval) wraps the arrays without " *
            "copying, so it needs `Int` sizes and `Vector{Int}`, `Vector{Int}`, " *
            "`Vector{T}` arrays; got $(typeof(m)), $(typeof(n)), $(typeof(colptr)), " *
            "$(typeof(rowval)), $(typeof(nzval)). Convert them explicitly, or use " *
            "`Jabr.canonicalize(m, n, colptr, rowval, nzval)`, which copies.",
        ),
    )
end

function SparseMatrixCSC(
    tri::Symbol, m::Integer, n::Integer, nzval::AbstractVector{T}
) where {T}
    return SparseMatrixCSC{T}(tri, Int(m), Int(n), collect(nzval))
end

Base.size(A::SparseMatrixCSC) = (A.m, A.n)
Base.size(A::SparseMatrixCSC, d::Integer) =
    if d == 1
        A.m
    elseif d == 2
        A.n
    else
        1
    end
Base.eltype(::SparseMatrixCSC{T}) where {T} = T
Base.IndexStyle(::Type{<:SparseMatrixCSC}) = IndexCartesian()
function Base.copy(A::SparseMatrixCSC{T}) where {T}
    return if A.dense
        SparseMatrixCSC{T}(A.triangular, A.m, A.n, copy(A.nzval))
    else
        SparseMatrixCSC{T}(A.m, A.n, copy(A.colptr), copy(A.rowval), copy(A.nzval))
    end
end

nnz(A::SparseMatrixCSC) = A.dense ? (
    if A.triangular === :full
        A.m * A.n
    elseif A.triangular === :lower
        A.n * (2 * A.m - A.n + 1) ÷ 2
    else
        A.n * (A.n + 1) ÷ 2
    end
) : length(A.nzval)

function Base.summary(A::SparseMatrixCSC)
    return if A.dense
        "$(A.m)×$(A.n) SparseMatrixCSC{$(eltype(A))} (dense $(A.triangular))"
    else
        "$(A.m)×$(A.n) SparseMatrixCSC{$(eltype(A))} with $(nnz(A)) stored entries"
    end
end

function Base.show(io::IO, A::SparseMatrixCSC)
    return print(io, summary(A))
end

# --- Construction -----------------------------------------------------------

"""
    SparseMatrixCSC(I, J, V, m, n)

Construct an `m×n` sparse matrix from triplet lists `I` (rows), `J` (columns)
and `V` (values). Duplicate entries are summed.
"""
function SparseMatrixCSC(
    I::AbstractVector{<:Integer},
    J::AbstractVector{<:Integer},
    V::AbstractVector,
    m::Integer,
    n::Integer,
)
    length(I) == length(J) == length(V) ||
        throw(DimensionMismatch("I, J, V must have equal lengths"))
    return _csc_from_coo(Int(m), Int(n), Int.(I), Int.(J), collect(V))
end

# Zig path: triplets already concrete `Vector{Int}`/`Vector{T}` (the assemblers
# preallocate exactly these). Skip the `Int.(I)`/`Int.(J)`/`collect(V)` copies.
function SparseMatrixCSC(
    I::Vector{Int}, J::Vector{Int}, V::Vector{T}, m::Integer, n::Integer
) where {T}
    length(I) == length(J) == length(V) ||
        throw(DimensionMismatch("I, J, V must have equal lengths"))
    return _csc_from_coo(Int(m), Int(n), I, J, V)
end

"""
    SparseMatrixCSC(A::AbstractMatrix)

Convert a dense (or otherwise indexable) matrix to a `SparseMatrixCSC`, dropping
exact zeros.
"""
function SparseMatrixCSC(A::AbstractMatrix)
    m, n = size(A)
    I = Int[]
    J = Int[]
    V = eltype(A)[]
    for j in 1:n, i in 1:m
        v = A[i, j]
        if !iszero(v)
            push!(I, i)
            push!(J, j)
            push!(V, v)
        end
    end
    return _csc_from_coo(m, n, I, J, V)
end

# Reusable scratch for `_sort_column!`: permutation buffers for the
# `sortperm!` fallback and counting/scatter buffers for the long-column
# counting sort.
mutable struct _ColumnSortScratch{T}
    ord::Vector{Int}
    ord2::Vector{Int}
    cnt::Vector{Int}
    bufrow::Vector{Int}
    bufval::Vector{T}
end

_ColumnSortScratch{T}() where {T} = _ColumnSortScratch{T}(Int[], Int[], Int[], Int[], T[])

# Counting sort of the `(rowval, nzval)` pairs in `[c0, c1]`, whose row indices
# all lie in `[lo, lo + span - 1]`. Stable for duplicate rows. `s.cnt` is kept
# zero outside the active span.
function _counting_sort_column!(
    rowval::Vector{Int},
    nzval::Vector{T},
    c0::Int,
    c1::Int,
    lo::Int,
    span::Int,
    s::_ColumnSortScratch{T},
) where {T}
    len = c1 - c0 + 1
    if length(s.cnt) < span + 1
        resize!(s.cnt, span + 1)
        fill!(s.cnt, 0)
    end
    if length(s.bufrow) < len
        resize!(s.bufrow, len)
        resize!(s.bufval, len)
    end
    @inbounds for i in c0:c1
        s.cnt[rowval[i] - lo + 1] += 1
    end
    acc = 0
    @inbounds for t in 1:span
        c = s.cnt[t]
        s.cnt[t] = acc + 1
        acc += c
    end
    @inbounds for i in c0:c1
        r = rowval[i]
        p = s.cnt[r - lo + 1]
        s.bufrow[p] = r
        s.bufval[p] = nzval[i]
        s.cnt[r - lo + 1] = p + 1
    end
    @inbounds for t in 1:span
        s.cnt[t] = 0
    end
    @inbounds for t in 1:len
        rowval[c0 + t - 1] = s.bufrow[t]
        nzval[c0 + t - 1] = s.bufval[t]
    end
    return nothing
end

# `sortperm!` + two `permute!` round-trips, for long columns whose row span is
# too large for a counting sort.
function _sortperm_column!(
    rowval::Vector{Int}, nzval::Vector{T}, c0::Int, c1::Int, s::_ColumnSortScratch{T}
) where {T}
    len = c1 - c0 + 1
    if length(s.ord) < len
        resize!(s.ord, len)
        resize!(s.ord2, len)
    end
    sortperm!(view(s.ord, 1:len), view(rowval, c0:c1))
    copyto!(view(s.ord2, 1:len), view(s.ord, 1:len))
    Base.permute!(view(rowval, c0:c1), view(s.ord, 1:len))
    Base.permute!(view(nzval, c0:c1), view(s.ord2, 1:len))
    return nothing
end

# Sort the `(rowval, nzval)` pairs in the inclusive 1-based range `[c0, c1]`,
# carrying the values along. Short columns keep the allocation-free insertion
# sort (behavior unchanged). Long columns first try an insertion pass with a
# work budget: a nearly ordered column (e.g. the arrow hub under faithful AMD,
# which arrives almost sorted) still costs O(len), while a badly ordered dense
# column bails out after O(len) shifts and is finished with a counting sort
# (O(len + row span)) or, for spread-out sparse columns, the `sortperm!`
# fallback — never the old O(len²) insertion sort. Row indices are unique
# inside a CSC column, so the result is independent of sort stability (the
# counting sort is stable anyway).
@inline function _sort_column!(
    rowval::Vector{Int}, nzval::Vector{T}, c0::Int, c1::Int, s::_ColumnSortScratch{T}
) where {T}
    len = c1 - c0 + 1
    if len > 64
        budget = 2 * (len - 1)
        shifts = 0
        bailed = false
        i = c0 + 1
        @inbounds while i <= c1
            ri = rowval[i]
            vi = nzval[i]
            p = i - 1
            while p >= c0 && rowval[p] > ri
                rowval[p + 1] = rowval[p]
                nzval[p + 1] = nzval[p]
                p -= 1
                shifts += 1
            end
            rowval[p + 1] = ri
            nzval[p + 1] = vi
            if shifts > budget
                bailed = true
                break
            end
            i += 1
        end
        bailed || return nothing

        lo = rowval[c0]
        hi = lo
        @inbounds for k in (c0 + 1):c1
            r = rowval[k]
            r < lo && (lo = r)
            r > hi && (hi = r)
        end
        span = hi - lo + 1
        # Counting sort walks the index span, so only use it when the span is
        # proportional to the column length; spread-out sparse columns stay on
        # the comparison fallback.
        if span <= 4 * len
            _counting_sort_column!(rowval, nzval, c0, c1, lo, span, s)
        else
            _sortperm_column!(rowval, nzval, c0, c1, s)
        end
    else
        # insertion sort (allocation-free)
        @inbounds for i in (c0 + 1):c1
            ri = rowval[i]
            vi = nzval[i]
            p = i - 1
            while p >= c0 && rowval[p] > ri
                rowval[p + 1] = rowval[p]
                nzval[p + 1] = nzval[p]
                p -= 1
            end
            rowval[p + 1] = ri
            nzval[p + 1] = vi
        end
    end
    return nothing
end

function _csc_from_coo(
    m::Int, n::Int, I::Vector{Int}, J::Vector{Int}, V::Vector{T}
) where {T}
    k = length(I)
    (m >= 0 && n >= 0) ||
        throw(ArgumentError("SparseMatrixCSC: negative dimensions ($m, $n)"))
    @inbounds for t in 1:k
        (1 <= I[t] <= m && 1 <= J[t] <= n) || throw(
            ArgumentError(
                "SparseMatrixCSC: entry ($(I[t]), $(J[t])) out of bounds for a $m×$n matrix",
            ),
        )
    end
    colptr = fill!(Vector{Int}(undef, n + 1), zero(Int))
    @inbounds for j in J
        colptr[j + 1] += 1
    end
    s = 0
    @inbounds for j in 1:n
        s += colptr[j]
        colptr[j] = s + 1
    end
    colptr[n + 1] = k + 1

    rowval = fill!(Vector{Int}(undef, k), zero(Int))
    nzval = fill!(Vector{T}(undef, k), zero(T))
    fillptr = copy(colptr)
    @inbounds for t in 1:k
        j = J[t]
        idx = fillptr[j]
        rowval[idx] = I[t]
        nzval[idx] = V[t]
        fillptr[j] += 1
    end

    # Sort within each column and combine duplicate entries. Short columns use
    # an allocation-free insertion sort; long columns use a counting sort when
    # their row span allows it, otherwise a radix sortperm — an O(len²)
    # insertion sort on a dense column would dominate.
    newrow = Int[]
    newval = T[]
    sizehint!(newrow, k)
    sizehint!(newval, k)
    newcolptr = fill!(Vector{Int}(undef, n + 1), zero(Int))
    scratch = _ColumnSortScratch{T}()
    @inbounds for j in 1:n
        newcolptr[j] = length(newrow) + 1
        c0 = colptr[j]
        c1 = colptr[j + 1] - 1
        _sort_column!(rowval, nzval, c0, c1, scratch)
        # combine duplicate rows (adjacent after the sort)
        p = c0
        while p <= c1
            r = rowval[p]
            v = nzval[p]
            p += 1
            while p <= c1 && rowval[p] == r
                v += nzval[p]
                p += 1
            end
            if !iszero(v)
                push!(newrow, r)
                push!(newval, v)
            end
        end
    end
    newcolptr[n + 1] = length(newrow) + 1

    return SparseMatrixCSC(m, n, newcolptr, newrow, newval)
end

# Pattern-only CSC (unit values) from column arrays that may repeat a row
# within a column (e.g. a symmetrized or condensed graph): repeated rows are
# removed with a stamp array in O(nnz) before construction, since a CSC never
# stores duplicates. `rowval` is compacted in place.
function _csc_pattern_dedup(m::Int, n::Int, colptr::Vector{Int}, rowval::Vector{Int})
    mark = zeros(Int, m)
    newptr = Vector{Int}(undef, n + 1)
    newptr[1] = 1
    w = 0
    @inbounds for j in 1:n
        for p in colptr[j]:(colptr[j + 1] - 1)
            r = rowval[p]
            if mark[r] != j
                mark[r] = j
                w += 1
                rowval[w] = r
            end
        end
        newptr[j + 1] = w + 1
    end
    resize!(rowval, w)
    return _csc_sort_rows!(m, n, newptr, rowval, ones(Float64, w))
end

@inline function _csc_sorted(
    m::Int, n::Int, colptr::Vector{Int}, rowval::Vector{Int}, nzval::Vector{T}
) where {T}
    return SparseMatrixCSC{T}(m, n, colptr, rowval, nzval, Val(:trusted_sorted))
end

"""
    Jabr.canonicalize(m, n, colptr, rowval, nzval) -> SparseMatrixCSC

Build a canonical `m×n` [`SparseMatrixCSC`](@ref) from raw CSC arrays whose row
indices may be unsorted or repeated within a column: the rows of every column
are sorted (values permuted with them) and duplicate `(row, column)` entries are
summed (the analog of SciPy's `sum_duplicates`; summed entries are kept even
when they cancel to zero). The inputs are never modified — the result owns new
arrays. `colptr` must still be a valid column pointer (length `n + 1`, starting
at 1, nondecreasing) and every row index must lie in `1:m`.

The raw constructor `SparseMatrixCSC(m, n, colptr, rowval, nzval)` does no such
work: it validates that the input is already canonical and throws an
`ArgumentError` otherwise.
"""
function canonicalize(
    m::Integer,
    n::Integer,
    colptr::AbstractVector{<:Integer},
    rowval::AbstractVector{<:Integer},
    nzval::AbstractVector{T},
) where {T}
    m = Int(m)
    n = Int(n)
    (m >= 0 && n >= 0) || throw(ArgumentError("canonicalize: negative dimensions ($m, $n)"))
    length(colptr) == n + 1 ||
        throw(ArgumentError("canonicalize: colptr must have length n + 1 = $(n + 1)"))
    length(rowval) == length(nzval) ||
        throw(ArgumentError("canonicalize: rowval and nzval lengths differ"))
    cp = Vector{Int}(colptr)
    (cp[1] == 1 && cp[end] == length(rowval) + 1) || throw(
        ArgumentError("canonicalize: colptr must start at 1 and end at length(rowval) + 1"),
    )
    rv = Vector{Int}(rowval)   # the `Vector` constructors always copy
    nz = Vector{T}(nzval)
    @inbounds for j in 1:n
        cp[j] <= cp[j + 1] ||
            throw(ArgumentError("canonicalize: colptr must be nondecreasing"))
    end
    @inbounds for r in rv
        1 <= r <= m || throw(ArgumentError("canonicalize: row index $r out of range 1:$m"))
    end
    scratch = _ColumnSortScratch{T}()
    newptr = Vector{Int}(undef, n + 1)
    newptr[1] = 1
    w = 0
    @inbounds for j in 1:n
        c0 = cp[j]
        c1 = cp[j + 1] - 1
        c0 < c1 && !issorted(view(rv, c0:c1)) && _sort_column!(rv, nz, c0, c1, scratch)
        p = c0
        while p <= c1
            r = rv[p]
            v = nz[p]
            p += 1
            while p <= c1 && rv[p] == r
                v += nz[p]
                p += 1
            end
            w += 1
            rv[w] = r
            nz[w] = v
        end
        newptr[j + 1] = w + 1
    end
    resize!(rv, w)
    resize!(nz, w)
    return SparseMatrixCSC{T}(m, n, newptr, rv, nz, Val(:trusted_sorted))
end

# Internal producers whose columns come out in arbitrary row order (e.g. the
# left/right-looking LU backends) sort their own, freshly allocated arrays in
# place here; duplicates still throw in the validating constructor.
function _csc_sort_rows!(
    m::Int, n::Int, colptr::Vector{Int}, rowval::Vector{Int}, nzval::Vector{T}
) where {T}
    scratch = nothing
    @inbounds for j in 1:n
        c0 = colptr[j]
        c1 = colptr[j + 1] - 1
        if c0 < c1 && !issorted(view(rowval, c0:c1))
            scratch === nothing && (scratch = _ColumnSortScratch{T}())
            _sort_column!(rowval, nzval, c0, c1, scratch)
        end
    end
    return SparseMatrixCSC{T}(m, n, colptr, rowval, nzval)
end

# Zig COO -> CSC for triplets whose (row, column) pairs are already unique
# (factor output columns). Sorts each column in place and skips the duplicate
# combine / second copying pass of `_csc_from_coo`.
function _csc_from_coo_nodup(
    m::Int, n::Int, I::Vector{Int}, J::Vector{Int}, V::Vector{T}; sorted_cols::Bool=false
) where {T}
    k = length(I)
    colptr = fill!(Vector{Int}(undef, n + 1), zero(Int))
    @inbounds for j in J
        colptr[j + 1] += 1
    end
    s = 0
    @inbounds for j in 1:n
        s += colptr[j]
        colptr[j] = s + 1
    end
    colptr[n + 1] = k + 1
    rowval = Vector{Int}(undef, k)
    nzval = Vector{T}(undef, k)
    fillptr = copy(colptr)
    @inbounds for t in 1:k
        j = J[t]
        idx = fillptr[j]
        rowval[idx] = I[t]
        nzval[idx] = V[t]
        fillptr[j] += 1
    end
    if !sorted_cols
        scratch = _ColumnSortScratch{T}()
        @inbounds for j in 1:n
            c0 = colptr[j]
            c1 = colptr[j + 1] - 1
            if c0 < c1
                _sort_column!(rowval, nzval, c0, c1, scratch)
            end
        end
    end
    return SparseMatrixCSC(m, n, colptr, rowval, nzval)
end

# --- Element access ---------------------------------------------------------

@inline function _getindex(A::SparseMatrixCSC, i::Int, j::Int)
    if A.dense
        if A.triangular === :full
            return A.nzval[(j - 1) * A.m + i] # COV_EXCL_LINE
        elseif A.triangular === :lower
            return i >= j ? A.nzval[_lower_packed(A.m, A.n, i, j)] : zero(eltype(A))
        else # :upper
            return i <= j ? A.nzval[_upper_packed(i, j)] : zero(eltype(A))
        end
    end
    c0 = A.colptr[j]
    c1 = A.colptr[j + 1] - 1
    @inbounds while c0 <= c1
        mid = (c0 + c1) >> 1
        r = A.rowval[mid]
        if r == i
            return A.nzval[mid]
        elseif r < i
            c0 = mid + 1
        else
            c1 = mid - 1
        end
    end
    return zero(eltype(A))
end

function Base.getindex(A::SparseMatrixCSC, i::Integer, j::Integer)
    @boundscheck checkbounds(A, i, j)
    return _getindex(A, Int(i), Int(j))
end

# An index vector as `Int` positions: a Boolean mask (as `Base`) selects the
# positions where it is `true` and must match the axis length.
function _index_positions(I::AbstractVector{Bool}, len::Int)
    length(I) == len || throw(BoundsError(1:len, I))
    return findall(I)
end
_index_positions(I::AbstractVector{<:Integer}, ::Int) = Int.(I)

function Base.getindex(
    A::SparseMatrixCSC, I::AbstractVector{<:Integer}, J::AbstractVector{<:Integer}
)
    Ii = _index_positions(I, A.m)
    Jj = _index_positions(J, A.n)
    @boundscheck checkbounds(A, Ii, Jj)
    A.dense && return SparseMatrixCSC(Matrix(A)[Ii, Jj])
    # O(nnz) extraction instead of the naive O(|I|·|J|) per-entry search:
    # `rowsel[rowptr[i]:(rowptr[i + 1] - 1)]` are the (ascending) submatrix
    # rows selected from old row `i` (several when `I` repeats `i`).
    rowptr = fill(0, A.m + 1)
    @inbounds for i in Ii
        rowptr[i + 1] += 1
    end
    rowptr[1] = 1
    @inbounds for i in 1:(A.m)
        rowptr[i + 1] += rowptr[i]
    end
    fillpos = rowptr[1:(A.m)]
    rowsel = Vector{Int}(undef, length(Ii))
    @inbounds for (ii, i) in enumerate(Ii)
        rowsel[fillpos[i]] = ii
        fillpos[i] += 1
    end
    Icoo = Int[]
    Jcoo = Int[]
    V = eltype(A)[]
    sizehint!(Icoo, length(A.nzval))
    sizehint!(Jcoo, length(A.nzval))
    sizehint!(V, length(A.nzval))
    for jj in 1:length(Jj)
        j = Jj[jj]
        @inbounds for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            r = A.rowval[p]
            for t in rowptr[r]:(rowptr[r + 1] - 1)
                push!(Icoo, rowsel[t])
                push!(Jcoo, jj)
                push!(V, A.nzval[p])
            end
        end
    end
    return _csc_from_coo(length(Ii), length(Jj), Icoo, Jcoo, V)
end

# A `:` with an index vector is a sparse submatrix too (as `A[I, J]` and
# `SparseArrays`); the generic `AbstractArray` fallback would build a dense
# `Matrix` (O(m·|J|) memory) by per-entry binary searches.
function Base.getindex(A::SparseMatrixCSC, ::Colon, J::AbstractVector{<:Integer})
    return A[1:(A.m), J]
end
function Base.getindex(A::SparseMatrixCSC, I::AbstractVector{<:Integer}, ::Colon)
    return A[I, 1:(A.n)]
end
Base.getindex(A::SparseMatrixCSC, ::Colon, ::Colon) = copy(A)

# Column / row views (dense), completing the `A[:, j]` / `A[i, :]` API.
function Base.getindex(A::SparseMatrixCSC, ::Colon, j::Integer)
    # `:` (not row 1): a column of a 0-row matrix is an empty vector.
    @boundscheck checkbounds(A, :, j)
    A.dense && return if A.triangular === :full
        A.nzval[((Int(j) - 1) * A.m + 1):(Int(j) * A.m)]
    else
        [_getindex(A, i, Int(j)) for i in 1:(A.m)]
    end
    c0 = A.colptr[j]
    c1 = A.colptr[j + 1] - 1
    out = fill!(Vector{eltype(A)}(undef, A.m), zero(eltype(A)))
    @inbounds for p in c0:c1
        out[A.rowval[p]] = A.nzval[p]
    end
    return out
end

function Base.getindex(A::SparseMatrixCSC, i::Integer, ::Colon)
    @boundscheck checkbounds(A, i, :)
    out = fill!(Vector{eltype(A)}(undef, A.n), zero(eltype(A)))
    for j in 1:(A.n)
        out[j] = _getindex(A, Int(i), j)
    end
    return out
end

# --- Transpose / adjoint ----------------------------------------------------

function Base.transpose(A::SparseMatrixCSC{T}; parallel=:none) where {T}
    return _transpose_impl(A, identity, _resolve_parallel(parallel))
end

Base.adjoint(A::SparseMatrixCSC{<:Real}; parallel=:none) = transpose(A; parallel=parallel)

function Base.adjoint(A::SparseMatrixCSC; parallel=:none)
    return _transpose_impl(A, conj, _resolve_parallel(parallel))
end

# COO extraction of `f(A)ᵀ` in parallel: each source column writes its own
# contiguous range of the preallocated triplet arrays (index `p` is exactly the
# CSC position), so the loop is embarrassingly parallel and deterministic.
function _transpose_impl(A::SparseMatrixCSC{T}, f, enabled::Bool) where {T}
    # Dense-backed factors store no colptr/rowval; `Matrix(A)` reconstructs the
    # full matrix (including the implicit zero triangle) and the
    # `SparseMatrixCSC(::AbstractMatrix)` constructor drops exact zeros, giving
    # the mathematically correct transpose.
    A.dense && return SparseMatrixCSC(f.(transpose(Matrix(A))))
    n = A.n
    m = A.m
    k = nnz(A)
    if !enabled
        # Direct two-pass CSC transpose: count destination column lengths, then
        # scatter source columns in ascending order. Because source columns are
        # visited in order, each destination column is filled sorted by row
        # without a COO intermediate or sorting pass.
        cp = A.colptr
        rv = A.rowval
        nv = A.nzval
        bp = zeros(Int, m + 1)
        @inbounds for p in 1:k
            bp[rv[p] + 1] += 1
        end
        bp[1] = 1
        @inbounds for i in 1:m
            bp[i + 1] += bp[i]
        end
        br = Vector{Int}(undef, k)
        bv = Vector{T}(undef, k)
        cur = copy(bp)
        @inbounds for j in 1:n
            for p in cp[j]:(cp[j + 1] - 1)
                i = rv[p]
                dst = cur[i]
                br[dst] = j
                bv[dst] = f(nv[p])
                cur[i] = dst + 1
            end
        end
        return SparseMatrixCSC(n, m, bp, br, bv)
    end
    I = Vector{Int}(undef, k)
    J = Vector{Int}(undef, k)
    V = Vector{T}(undef, k)
    _parfor(1:n, enabled; min_elems=1) do j
        c0 = A.colptr[j]
        c1 = A.colptr[j + 1] - 1
        @inbounds for p in c0:c1
            I[p] = j
            J[p] = A.rowval[p]
            V[p] = f(A.nzval[p])
        end
    end
    return _csc_from_coo(n, m, I, J, V)
end

# --- Densification ----------------------------------------------------------

function Base.Matrix(A::SparseMatrixCSC{T}; parallel=:none)::Matrix{T} where {T}
    enabled = _resolve_parallel(parallel)
    if A.dense
        if A.triangular === :full
            M = Matrix{T}(undef, A.m, A.n) # COV_EXCL_LINE
            copyto!(M, A.nzval) # COV_EXCL_LINE
            return M # COV_EXCL_LINE
        else
            Md = fill!(Matrix{T}(undef, A.m, A.n), zero(T))
            if A.triangular === :lower
                k = 0
                @inbounds for j in 1:(A.n)
                    cnt = A.m - j + 1
                    copyto!(Md, (j - 1) * A.m + j, A.nzval, k + 1, cnt)
                    k += cnt
                end
            else # :upper
                k = 0
                @inbounds for j in 1:(A.n)
                    cnt = min(j, A.m)
                    copyto!(Md, (j - 1) * A.m + 1, A.nzval, k + 1, cnt)
                    k += cnt
                end
            end
            return Md
        end
    end
    if A.m * A.n == length(A.nzval)  # fully-dense CSC: nzval is already column-major
        M = Matrix{T}(undef, A.m, A.n)
        copyto!(M, A.nzval)
        return M
    end
    M = fill!(Matrix{T}(undef, A.m, A.n), zero(T))
    _parfor(1:(A.n), enabled; min_elems=1) do j
        @inbounds for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            M[A.rowval[p], j] = A.nzval[p]
        end
    end
    return M
end

Base.Array(A::SparseMatrixCSC; parallel=:none) = Matrix(A; parallel=parallel)

# --- Triangle extraction ----------------------------------------------------

function _tril(A::SparseMatrixCSC{T}, k::Int) where {T}
    if A.dense
        M = Matrix(A)::Matrix{T}
        return SparseMatrixCSC(_dense_tril(M, k)::Matrix{T})
    end
    I = Int[]
    J = Int[]
    V = T[]
    @inbounds for j in 1:(A.n), p in A.colptr[j]:(A.colptr[j + 1] - 1)
        i = A.rowval[p]
        i >= j - k || continue
        push!(I, i)
        push!(J, j)
        push!(V, A.nzval[p])
    end
    return _csc_from_coo(A.m, A.n, I, J, V)
end

function _triu(A::SparseMatrixCSC{T}, k::Int) where {T}
    if A.dense
        M = Matrix(A)::Matrix{T}
        return SparseMatrixCSC(_dense_triu(M, k)::Matrix{T})
    end
    I = Int[]
    J = Int[]
    V = T[]
    @inbounds for j in 1:(A.n), p in A.colptr[j]:(A.colptr[j + 1] - 1)
        i = A.rowval[p]
        i <= j - k || continue
        push!(I, i)
        push!(J, j)
        push!(V, A.nzval[p])
    end
    return _csc_from_coo(A.m, A.n, I, J, V)
end

tril(A::SparseMatrixCSC, k::Integer) = _tril(A, Int(k))
tril(A::SparseMatrixCSC) = _tril(A, 0)
triu(A::SparseMatrixCSC, k::Integer) = _triu(A, Int(k))
triu(A::SparseMatrixCSC) = _triu(A, 0)

# --- Symmetric permutation A[p, p] ------------------------------------------

function _permute_sym(A::SparseMatrixCSC, p::Vector{Int}, ip::Vector{Int}; parallel=:none)
    n = A.n
    # Zig path: identity permutation (natural ordering). The columns are already
    # sorted and the factorization only reads the matrix, so alias it directly
    # instead of copying + re-sorting every column.
    ident = true
    @inbounds for j in 1:n
        if p[j] != j
            ident = false
            break
        end
    end
    ident && return A
    A.dense && return SparseMatrixCSC(Matrix(A)[p, p])
    colptr = fill!(Vector{Int}(undef, n + 1), zero(Int))
    @inbounds for jj in 1:n
        c = p[jj]
        colptr[jj + 1] = colptr[jj] + (A.colptr[c + 1] - A.colptr[c])
    end
    rowval = fill!(Vector{Int}(undef, colptr[n + 1]), zero(Int))
    nzval = fill!(Vector{eltype(A)}(undef, colptr[n + 1]), zero(eltype(A)))
    # Each output column writes its own contiguous region (idx ∈ [colptr[jj],
    # colptr[jj+1])). Serial: threading this O(nnz) copy was measured ~1.5×
    # *slower* at 8 threads (the per-column work is a handful of entries).
    @inbounds for jj in 1:n
        c = p[jj]
        for k in A.colptr[c]:(A.colptr[c + 1] - 1)
            idx = colptr[jj] + (k - A.colptr[c]) + 1
            rowval[idx] = ip[A.rowval[k]]
            nzval[idx] = A.nzval[k]
        end
    end
    # Shift to 1-based pointers and sort each column in place. Permuted row
    # indices arrive in arbitrary order; a dense hub column (AMD puts the
    # high-degree vertex last for arrow-like matrices) would make an
    # unconditional insertion sort O(len²), so long columns go through the
    # shared `_sort_column!` fallback.
    colptr .+= 1
    scratch = _ColumnSortScratch{eltype(A)}()
    @inbounds for jj in 1:n
        c0 = colptr[jj]
        c1 = colptr[jj + 1] - 1
        _sort_column!(rowval, nzval, c0, c1, scratch)
    end
    return _csc_sort_rows!(n, n, colptr, rowval, nzval)
end

# --- Basic arithmetic -------------------------------------------------------
#
# CSC × vector is serial: the parallel scatter (atomic or per-thread-buffer
# reduction) was measured 3–5× *slower* than serial at 8 threads on a 5-point
# Laplacian (the columns are thin, so the atomic contention / merge pass
# overhead dominates). The `reduction` keyword is accepted for API compatibility
# but is a no-op; an explicit `parallel = true` throws (serial only). See the threading benchmark in the commit history.

# Dense-backed factors store no colptr/rowval; route them through the sparse
# representation for the structural operations below (dense data is small).
_to_sparse_repr(A::SparseMatrixCSC) = A.dense ? SparseMatrixCSC(Matrix(A)) : A

function Base.:*(
    A::SparseMatrixCSC, x::AbstractVector; parallel=:none, reduction=:deterministic
)
    _resolve_serial(parallel, "the sparse matrix-vector product")
    length(x) == A.n || throw(DimensionMismatch())
    T = promote_type(eltype(A), eltype(x))
    y = fill!(Vector{T}(undef, A.m), zero(T))
    return mul!(y, A, x)
end

function mul!(
    y::AbstractVector,
    A::SparseMatrixCSC,
    x::AbstractVector;
    parallel=:none,
    reduction=:deterministic,
)
    _resolve_serial(parallel, "the sparse matrix-vector product")
    return _mul_csc!(y, A, x, one(eltype(y)), zero(eltype(y)))
end

function mul!(
    y::AbstractVector,
    A::SparseMatrixCSC,
    x::AbstractVector,
    α::Number,
    β::Number;
    parallel=:none,
    reduction=:deterministic,
)
    _resolve_serial(parallel, "the sparse matrix-vector product")
    return _mul_csc!(y, A, x, α, β)
end

function _mul_csc!(
    y::AbstractVector, A::SparseMatrixCSC, x::AbstractVector, α::Number, β::Number
)
    length(x) == A.n || throw(DimensionMismatch())
    length(y) == A.m || throw(DimensionMismatch())
    # `y` is zeroed/scaled before `x` is read: an aliased input would be
    # silently overwritten (as the dense `mul!`, throw instead).
    (Base.mightalias(y, x) || Base.mightalias(y, A.nzval)) &&
        throw(ArgumentError("output vector must not be aliased with an input"))
    if iszero(β)
        fill!(y, zero(eltype(y)))
    elseif !isone(β) # COV_EXCL_LINE
        y .*= β # COV_EXCL_LINE
    end
    iszero(α) && return y
    if A.dense
        # `:full` nzval is already column-major dense — reshape (zero-copy) into a
        # StridedMatrix for BLAS instead of materializing a fresh `Matrix(A)`.
        A.triangular === :full && # COV_EXCL_LINE
            return mul!(y, reshape(A.nzval, A.m, A.n), x, α, one(eltype(y)))
        return mul!(y, Matrix(A), x, α, one(eltype(y))) # COV_EXCL_LINE
    end
    @inbounds for j in 1:(A.n)
        # No `iszero(x[j])` skip: a stored Inf/NaN times a zero entry of `x`
        # is NaN, as in the dense product (and `SparseArrays`).
        αxj = α * x[j]
        for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            y[A.rowval[p]] = muladd(A.nzval[p], αxj, y[A.rowval[p]])
        end
    end
    return y
end

function norm(A::SparseMatrixCSC, p::Real=2)
    # dense-backed factors store only one triangle; norm them through the full
    # reconstruction so the entrywise p-norm sees the missing half.
    # Mirrors `LinearAlgebra.norm(itr, p)` on the dense twin: for matrices the
    # p-norms are *entrywise* (p=1 sum of |entries|, p=Inf max |entry|, p=2
    # Frobenius), so dense and sparse inputs agree exactly.
    A.dense && return _dense_norm(Matrix(A), p)
    if p == 2
        return _frobenius(A.nzval, eltype(A))
    elseif p == 1
        return sum(abs, A.nzval)
    elseif p == Inf
        return maximum(abs, A.nzval; init=zero(real(eltype(A))))
    else
        throw(ArgumentError("norm p=$p not supported"))
    end
end

# Sparse ± sparse via COO accumulation (duplicates summed), so `K - K'`,
# `isapprox`, and `==` work on the native type without densifying.
function _sp_addsub(A::SparseMatrixCSC, B::SparseMatrixCSC, sgn)
    size(A) == size(B) || throw(DimensionMismatch("matrix dimensions must agree"))
    A = _to_sparse_repr(A)
    B = _to_sparse_repr(B)
    T = promote_type(eltype(A), eltype(B))
    I = Int[]
    J = Int[]
    V = T[]
    sizehint!.((I, J, V), nnz(A) + nnz(B))
    @inbounds for j in 1:(A.n), p in A.colptr[j]:(A.colptr[j + 1] - 1)
        push!(I, A.rowval[p])
        push!(J, j)
        push!(V, A.nzval[p])
    end
    @inbounds for j in 1:(B.n), p in B.colptr[j]:(B.colptr[j + 1] - 1)
        push!(I, B.rowval[p])
        push!(J, j)
        push!(V, sgn(B.nzval[p]))
    end
    return _csc_from_coo(A.m, A.n, I, J, V)
end

Base.:+(A::SparseMatrixCSC, B::SparseMatrixCSC) = _sp_addsub(A, B, +)
Base.:-(A::SparseMatrixCSC, B::SparseMatrixCSC) = _sp_addsub(A, B, -)

function Base.:-(A::SparseMatrixCSC{T}) where {T}
    return if A.dense
        SparseMatrixCSC{T}(A.triangular, A.m, A.n, -copy(A.nzval))
    else
        SparseMatrixCSC(A.m, A.n, copy(A.colptr), copy(A.rowval), -copy(A.nzval))
    end
end

function Base.:*(α::Number, A::SparseMatrixCSC{T}) where {T}
    return if A.dense
        SparseMatrixCSC{promote_type(T, typeof(α))}(
            A.triangular, A.m, A.n, α .* copy(A.nzval)
        )
    else
        SparseMatrixCSC(A.m, A.n, copy(A.colptr), copy(A.rowval), α .* copy(A.nzval))
    end
end
Base.:*(A::SparseMatrixCSC, α::Number) = α * A

# Elementwise vector equality (a plain loop rather than Base's memcmp-backed
# `==`, so reverse-mode AD can differentiate the comparison's surrounding code).
function _veq(a::AbstractVector, b::AbstractVector)
    length(a) == length(b) || return false
    @inbounds for i in eachindex(a)
        a[i] == b[i] || return false
    end
    return true
end

# Value equality (as for any `AbstractMatrix`): structurally absent entries
# compare equal to explicitly stored zeros.
function Base.:(==)(A::SparseMatrixCSC, B::SparseMatrixCSC)
    size(A) == size(B) || return false
    if A.dense || B.dense
        A.dense && B.dense && A.triangular == B.triangular && return _veq(A.nzval, B.nzval)
        return Matrix(A) == Matrix(B)
    end
    _veq(A.colptr, B.colptr) && _veq(A.rowval, B.rowval) && return _veq(A.nzval, B.nzval)
    return _sparse_values_equal(A, B)
end

# Column-wise merge of two sorted sparse columns, treating missing entries as 0.
function _sparse_values_equal(A::SparseMatrixCSC, B::SparseMatrixCSC)
    @inbounds for j in 1:(A.n)
        pa = A.colptr[j]
        pb = B.colptr[j]
        ea = A.colptr[j + 1]
        eb = B.colptr[j + 1]
        while pa < ea || pb < eb
            ra = pa < ea ? A.rowval[pa] : typemax(Int)
            rb = pb < eb ? B.rowval[pb] : typemax(Int)
            if ra == rb
                A.nzval[pa] == B.nzval[pb] || return false
                pa += 1
                pb += 1
            elseif ra < rb
                iszero(A.nzval[pa]) || return false
                pa += 1
            else
                iszero(B.nzval[pb]) || return false
                pb += 1
            end
        end
    end
    return true
end

# --- Structural predicates (O(nnz)) -----------------------------------------

# As `LinearAlgebra.istril(A, k)`: zero above the `k`-th superdiagonal
# (`A[i, j] == 0` for `j - i > k`). Value-based like the dense twin and
# `SparseArrays`: an explicitly stored zero does not count.
function istril(A::SparseMatrixCSC, k::Integer=0)
    kk = Int(k)
    A.dense && return _dense_istril(Matrix(A), kk)
    @inbounds for j in 1:(A.n), p in A.colptr[j]:(A.colptr[j + 1] - 1)
        A.rowval[p] >= j - kk || iszero(A.nzval[p]) || return false
    end
    return true
end

# As `LinearAlgebra.istriu(A, k)`: zero below the `k`-th superdiagonal
# (`A[i, j] == 0` for `j - i < k`); value-based as `istril`.
function istriu(A::SparseMatrixCSC, k::Integer=0)
    kk = Int(k)
    A.dense && return _dense_istriu(Matrix(A), kk)
    @inbounds for j in 1:(A.n), p in A.colptr[j]:(A.colptr[j + 1] - 1)
        A.rowval[p] <= j - kk || iszero(A.nzval[p]) || return false
    end
    return true
end

# Structural triangularity of the stored pattern (explicit zeros included), for
# the triangular solves, which read the diagonal as the first (lower) or last
# (upper) stored entry of each column. A dense-backed matrix is structurally
# its value pattern (its CSC form drops zeros).
function _pattern_istril(A::SparseMatrixCSC)
    A.dense && return istril(A)
    @inbounds for j in 1:(A.n), p in A.colptr[j]:(A.colptr[j + 1] - 1)
        A.rowval[p] >= j || return false
    end
    return true
end
function _pattern_istriu(A::SparseMatrixCSC)
    A.dense && return istriu(A)
    @inbounds for j in 1:(A.n), p in A.colptr[j]:(A.colptr[j + 1] - 1)
        A.rowval[p] <= j || return false
    end
    return true
end

function issymmetric(A::SparseMatrixCSC)
    return A.dense ? _dense_issymmetric(Matrix(A)) : A == transpose(A)
end
ishermitian(A::SparseMatrixCSC) = A.dense ? _dense_ishermitian(Matrix(A)) : A == adjoint(A)

# --- dense fallback helpers (no LinearAlgebra dependency) --------------------
function _dense_tril(M::AbstractMatrix{T}, k::Int) where {T}
    m, n = size(M)
    out = zeros(T, m, n)
    @inbounds for j in 1:n, i in 1:m
        i >= j - k && (out[i, j] = M[i, j])
    end
    return out
end
function _dense_triu(M::AbstractMatrix{T}, k::Int) where {T}
    m, n = size(M)
    out = zeros(T, m, n)
    @inbounds for j in 1:n, i in 1:m
        i <= j - k && (out[i, j] = M[i, j])
    end
    return out
end
function _dense_norm(M::AbstractMatrix{T}, p::Real) where {T}
    if p == 2
        return _frobenius(M, T)
    elseif p == 1
        s = zero(real(T))
        for v in M
            s += abs(v)
        end
        return s
    elseif p == Inf
        s = zero(real(T))
        for v in M
            s = max(s, abs(v))
        end
        return s
    end
    return throw(ArgumentError("norm p=$p not supported"))
end
# 2-norm of the entries of `v` (element type `T`) as `LinearAlgebra.norm`: the
# plain sum of squares, rescaled by the largest magnitude when it overflows or
# underflows (a bare `sqrt(sum(abs2, v))` gives `Inf` for entries near 1e200
# and 0 for entries near 1e-200). Non-float element types (integers, AD duals)
# keep the plain sum.
function _frobenius(v, ::Type{T}) where {T}
    R = real(T)
    s = zero(R)
    for x in v
        s += abs2(x)
    end
    R <: AbstractFloat || return sqrt(s)
    isfinite(s) && s >= floatmin(R) && return sqrt(s)
    amax = zero(R)
    for x in v
        amax = max(amax, abs(x))  # NaN propagates through `max`
    end
    (iszero(amax) || !isfinite(amax)) && return amax
    t = zero(R)
    for x in v
        t += abs2(x / amax)
    end
    return amax * sqrt(t)
end
function _dense_istril(M::AbstractMatrix, k::Int)
    m, n = size(M)
    @inbounds for j in 1:n, i in 1:m
        i < j - k && !iszero(M[i, j]) && return false
    end
    return true
end
function _dense_istriu(M::AbstractMatrix, k::Int)
    m, n = size(M)
    @inbounds for j in 1:n, i in 1:m
        i > j - k && !iszero(M[i, j]) && return false
    end
    return true
end
function _dense_issymmetric(M::AbstractMatrix)
    m, n = size(M)
    m == n || return false
    @inbounds for j in 1:n, i in 1:(j - 1)
        M[i, j] == M[j, i] || return false
    end
    return true
end
function _dense_ishermitian(M::AbstractMatrix)
    m, n = size(M)
    m == n || return false
    @inbounds for j in 1:n
        isreal(M[j, j]) || return false
        for i in 1:(j - 1)
            M[i, j] == conj(M[j, i]) || return false
        end
    end
    return true
end
