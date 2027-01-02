# Dense factorizations on the Jabr matrix families.
#
# The Julia-family matrices (`Jabr.Julia`) run the pure-Julia implementations
# below on top of the Julia BLAS-3 kernels.  The Zig-family matrices
# (`Jabr.Zig`) run the native Zig implementations through the C ABI (with
# 1-based pivot arrays supplied by this wrapper) on top of the Zig BLAS-3
# kernels.  No host BLAS/LAPACK routine is called by either path.
#
# Algorithms: blocked right-looking Cholesky, Bunch-Kaufman / unpivoted LDLT,
# blocked Householder QR (with optional column pivoting), Householder LQ via
# the QR of the adjoint, and blocked LU with partial pivoting.

# `PosDefException`/`SingularException` are deliberately not exported: they
# would clash with LinearAlgebra's exports under `using LinearAlgebra, Jabr`.
# Refer to them as `Jabr.PosDefException`/`Jabr.SingularException`.
export CholeskyFactor, LDLTFactor, LUFactor, QRFactor, LQFactor

"""
    PosDefException(info::Int)

Thrown by [`cholesky`](@ref) when `check=true` and pivot `info` is not
positive definite.
"""
struct PosDefException <: Exception
    info::Int
end
function Base.showerror(io::IO, e::PosDefException)
    return print(
        io,
        "PosDefException: matrix is not positive definite; factorization failed at pivot ",
        e.info,
    )
end

"""
    SingularException(info::Int)

Thrown by dense factorizations when a required pivot is exactly zero (or NaN
for LDLT).
"""
struct SingularException <: Exception
    info::Int
end
function Base.showerror(io::IO, e::SingularException)
    return print(io, "SingularException: matrix is singular at pivot ", e.info)
end

abstract type AbstractFactorization{T} end
abstract type AbstractDenseFactorization{T} <: AbstractFactorization{T} end

# ---------------------------------------------------------------------------
# Small helpers shared by the factorization algorithms
# ---------------------------------------------------------------------------

_family_src_dense(A) = _family_src(A)
_is_zig_dense(A) = _family_src_dense(A) isa Zig.LayoutMatrix
# The real type of `T`; an abstract element type (e.g. `Real`) keeps its
# abstract real type (`typeof(real(zero(Real)))` would be `Int`, and storing a
# pivot magnitude in it throws `InexactError`).
function _real_type(::Type{T}) where {T}
    return isconcretetype(T) ? typeof(real(zero(T))) : (T <: Real ? T : Real)
end

# Dense factorizations divide by pivots: an integer matrix would throw an
# `InexactError` from deep inside a kernel. Reject it up front (convert
# explicitly rather than promote silently).
function _check_factor_eltype(::Type{T}, name::Symbol) where {T}
    T <: Union{Integer,Complex{<:Integer}} && throw(
        ArgumentError(
            "Jabr.$name needs a floating-point (or other field) element type, got $T; " *
            "convert explicitly, e.g. `Jabr.$name(float.(A))`",
        ),
    )
    return nothing
end

# A leading-dimension pad of one cache line (64 bytes) for the factor storage.
# Factorization updates operate on subviews of a single column-major matrix;
# when the column stride is a multiple of 1 KiB (e.g. power-of-two sizes from
# 128 Float64 rows), every row of the transposed (row-major) kernel view maps
# to the same few cache sets. Padding the leading dimension breaks that
# aliasing while the kernels run. Before a factor is returned,
# `_tight_factor` shifts its columns in place to ld = m, so public factor
# storage is always tight (and `unbox`-able). Other heights are never padded,
# which bounds the extra memory to 64 bytes per KiB of column.
@inline function _factor_ld_pad(::Type{T}, m::Int) where {T}
    pad = if T === Float64
        8
    elseif T === Float32
        16
    elseif T === ComplexF64
        4
    elseif T === ComplexF32
        8
    else
        0
    end
    # Only the four fixed-size scalars pad; never take `sizeof` of other
    # (possibly abstract, e.g. `Real`) element types.
    pad == 0 && return 0
    bytes = m * sizeof(T)
    return (bytes >= 1024 && bytes % 1024 == 0) ? pad : 0
end

# Column-major factor storage of the same family as A, padded per
# `_factor_ld_pad` when `padded` (factorization outputs and their scratch).
function _factor_alloc_like(A, ::Type{T}, m::Int, n::Int, padded::Bool=true) where {T}
    pad = padded && n > 0 ? _factor_ld_pad(T, m) : 0
    if _is_zig_dense(A)
        pad == 0 && return Zig.ColMajorMatrix{T}(undef, m, n)
        return view(Zig.ColMajorMatrix{T}(undef, m + pad, n), 1:m, 1:n)
    else
        pad == 0 && return Julia.ColMajorMatrix{T}(undef, m, n)
        return view(Julia.ColMajorMatrix{T}(undef, m + pad, n), 1:m, 1:n)
    end
end
function _dense_factor_alloc_like(A, ::Type{T}, m::Int, n::Int) where {T}
    return _factor_alloc_like(A, T, m, n)
end

# Make a factor computed in padded storage (`_factor_alloc_like`) tight: move
# each column down to stride `m` inside the same buffer (left to right, so a
# column never overwrites one that has not moved yet; `unsafe_copyto!` on
# pointers is a memmove) and return a tight matrix over that memory. Only
# call it on fresh factor storage nothing else references.
#
# With `threads > 1` (large factors only) the columns are split into
# contiguous chunks moved concurrently. A chunk's destinations can overlap
# only the sources of the last few columns of the chunk before it, so those
# columns are first saved to scratch (all chunks, in parallel); after that
# every chunk moves left to right independently.
function _tight_factor(F::AbstractLayoutMatrix{T,ColMajor}, threads::Integer=1) where {T}
    m, n, ld = F.rows, F.cols, F.ld
    ld == m && return F
    nw = isbitstype(T) ? min(Int(threads), Threads.nthreads(), (n - 1) ÷ 64) : 1
    nw = widemul(m, n) * sizeof(T) >= (1 << 22) ? nw : 1
    GC.@preserve F begin
        p = pointer(F)
        if nw <= 1
            for j in 1:(n - 1)
                unsafe_copyto!(p + j * m * sizeof(T), p + j * ld * sizeof(T), m)
            end
        else
            _tight_move_threaded!(p, m, n, ld, nw)
        end
    end
    return if F isa Zig.LayoutMatrix
        Zig.LayoutMatrix{T,ColMajor}(F.mem, F.offset, m, n, m)
    else
        Julia.LayoutMatrix{T,ColMajor}(F.mem, F.offset, m, n, m)
    end
end

function _tight_move_threaded!(p::Ptr{T}, m::Int, n::Int, ld::Int, nw::Int) where {T}
    # Chunk t moves columns [c[t], c[t+1]) (column 0 stays in place).
    c = [1 + div((n - 1) * t, nw) for t in 0:nw]
    # Columns of chunk t whose source reaches the next chunk's first
    # destination c[t+1]*m: i*ld + m > c[t+1]*m.
    s = [max(c[t], div(c[t + 1] * m - m, ld) + 1) for t in 1:nw]
    off = zeros(Int, nw + 1)
    for t in 1:nw
        off[t + 1] = off[t] + (c[t + 1] - s[t]) * m
    end
    scratch = Vector{T}(undef, off[end])
    GC.@preserve scratch begin
        q = pointer(scratch)
        sz = sizeof(T)
        JuliaBlas3._run_parallel_workers(
            nw,
            w -> begin
                t = w + 1
                for i in s[t]:(c[t + 1] - 1)
                    unsafe_copyto!(q + (off[t] + (i - s[t]) * m) * sz, p + i * ld * sz, m)
                end
            end,
        )
        JuliaBlas3._run_parallel_workers(
            nw,
            w -> begin
                t = w + 1
                for i in c[t]:(s[t] - 1)
                    unsafe_copyto!(p + i * m * sz, p + i * ld * sz, m)
                end
                for i in s[t]:(c[t + 1] - 1)
                    unsafe_copyto!(p + i * m * sz, q + (off[t] + (i - s[t]) * m) * sz, m)
                end
            end,
        )
    end
    return nothing
end

# Reusable padded Cholesky scratch buffer in a workspace. Factoring there keeps
# the cache-conflict-avoiding leading dimension without faulting in a second
# set of pages in the returned tight factor.
function _chol_scratch_matrix(ws::_JLB.Workspace{T}, n::Int) where {T}
    pad = _factor_ld_pad(T, n)
    ld = n + pad
    need = (n - 1) * ld + n
    length(ws.scratch) < need && resize!(ws.scratch, need)
    return Julia.ColMajorMatrix{T}(ws.scratch, n, n; ld=ld)
end

function _chol_scratch_matrix(ws::Zig.Workspace{T}, n::Int) where {T}
    pad = _factor_ld_pad(T, n)
    ld = n + pad
    need = (n - 1) * ld + n
    length(ws.scratch) < need && resize!(ws.scratch, need)
    return Zig.ColMajorMatrix{T}(ws.scratch, n, n; ld=ld)
end

# Copy the lower triangle of a factored padded scratch matrix into the tight
# output storage; columns are independent so large copies split over workers.
function _chol_copy_lower!(
    F::AbstractLayoutMatrix{T,ColMajor},
    S::AbstractLayoutMatrix{T,ColMajor},
    threads::Integer,
) where {T}
    n = S.rows
    ldF, ldS = F.ld, S.ld
    pF, pS = pointer(F), pointer(S)
    bytes = sizeof(T)
    nw = n >= 256 ? clamp(min(Int(threads), Threads.nthreads()), 1, n) : 1
    GC.@preserve F S begin
        if nw <= 1
            for j in 0:(n - 1)
                unsafe_copyto!(
                    pF + (j * ldF + j) * bytes, pS + (j * ldS + j) * bytes, n - j
                )
            end
        else
            _JLB._run_parallel_workers(
                nw,
                t -> begin
                    j0 = div(n * t, nw)
                    j1 = div(n * (t + 1), nw)
                    for j in j0:(j1 - 1)
                        unsafe_copyto!(
                            pF + (j * ldF + j) * bytes,
                            pS + (j * ldS + j) * bytes,
                            n - j,
                        )
                    end
                end,
            )
        end
    end
    return F
end

# Tight (unpadded) column-major output of the same family as A, for results
# such as eigenvectors and singular vectors that callers expect to `unbox`.
function _tight_alloc_like(A, ::Type{T}, m::Int, n::Int) where {T}
    return _factor_alloc_like(A, T, m, n, false)
end

function _dense_factor_workspace(A, ::Type{T}, ws, threads::Integer) where {T}
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    if _is_zig_dense(A)
        w = ws === nothing ? _cached_ws(Zig.Workspace, T, threads) : ws
        w isa Zig.Workspace{T} || throw(
            ArgumentError("a Zig-family factorization needs a Jabr.Zig.Workspace{$T}")
        )
        _ws_threads(w, threads)
        return w
    else
        w = ws === nothing ? _cached_ws(_JLB.Workspace, T, threads) : ws
        w isa JuliaBlas3.Workspace{T} || throw(
            ArgumentError(
                "a Julia-family factorization needs a Jabr.JuliaBlas3.Workspace{$T}"
            ),
        )
        _ws_threads(w, threads)
        return w
    end
end

@inline _adj_scalar(x, herm::Bool) = herm ? conj(x) : x

# `(source, upper, herm)` of a symmetric/Hermitian operand: Jabr views,
# LinearAlgebra `Symmetric`/`Hermitian` (via the extension), their
# transposes/adjoints and `conjview`s all go through `_sym_parts` (packed
# symmetric/Hermitian matrices through `_pk_parts`), so a complex symmetric
# wrapper is never read as Hermitian.  Any other matrix is
# read as Hermitian from triangle `uplo`.
function _sym_source(A::AbstractMatrix, uplo)
    k = _kind(A)
    if k === :sym
        P, upper, herm, cj = _sym_parts(A)
        return (cj ? conjview(P) : P), upper, herm
    elseif k === :psym
        # Packed operands index as full matrices; only the symmetry kind
        # comes from the (unwrapped) packed type.
        P, _ = _pk_parts(A)
        return A, true, P isa AbstractPackedHermitian
    end
    return A, _parse_uplo(uplo) === :U, true
end

# Exact (by value) symmetry tests of a plain matrix, as LinearAlgebra's
# `ishermitian`/`issymmetric`, except that two NaNs count as equal: a NaN entry
# is reported by the factorization (failed pivot), not as an asymmetry.
@inline _sym_eq(x, y) = x == y || (isnan(x) && isnan(y))
# The symmetry checks compare A[i, j] with A[j, i] tile by tile (32 x 32), so
# both the column and the transposed row accesses stay in cache; an
# element-by-element sweep reads one operand with stride `ld` and cost about
# a tenth of a Float64 Cholesky at n = 1024.
const _SYM_CHECK_TILE = 32

@inline function _sym_tile_ok(A::AbstractMatrix, i0, i1, j0, j1, herm::Bool)
    @inbounds for j in j0:j1, i in max(i0, j + 1):i1
        y = A[j, i]
        _sym_eq(A[i, j], herm ? conj(y) : y) || return false
    end
    return true
end

function _dense_sym_check(A::AbstractMatrix, herm::Bool)
    n = size(A, 1)
    if herm
        @inbounds for j in 1:n
            d = A[j, j]
            (isreal(d) || isnan(d)) || return false
        end
    end
    B = _SYM_CHECK_TILE
    for j0 in 1:B:n
        j1 = min(n, j0 + B - 1)
        for i0 in j0:B:n
            _sym_tile_ok(A, i0, min(n, i0 + B - 1), j0, j1, herm) || return false
        end
    end
    return true
end
_dense_is_herm(A::AbstractMatrix) = _dense_sym_check(A, true)
_dense_is_sym(A::AbstractMatrix) = _dense_sym_check(A, false)

@noinline function _throw_dense_not_sym(A::AbstractMatrix, name::Symbol)
    n = size(A, 1)
    lo = any(!iszero(A[i, j]) for j in 1:n for i in (j + 1):n)
    up = any(!iszero(A[i, j]) for j in 1:n for i in 1:(j - 1))
    what = if lo && !up
        "stores only its lower triangle"
    elseif up && !lo
        "stores only its upper triangle"
    else
        "is not " * (name === :cholesky ? "Hermitian" : "Hermitian or symmetric")
    end
    ul = (lo && !up) ? ":L" : ":U"
    wrap = if name === :cholesky
        "`Jabr.hermitian(A, $ul)`"
    else
        "`Jabr.hermitian(A, $ul)` or `Jabr.symmetric(A, $ul)`"
    end
    throw(
        ArgumentError(
            "Jabr.$name: the matrix $what; pass the full matrix, or wrap it " *
            "with $wrap (or a LinearAlgebra `Hermitian`/`Symmetric`) to use one triangle",
        ),
    )
end

# `(source, upper, herm)` of the operand of `cholesky`/`ldlt`:
#   * symmetric/Hermitian (and packed) views as `_sym_source`;
#   * triangular views (Jabr or LinearAlgebra, packed): the stored triangle,
#     read as Hermitian (`cholesky`; `ldlt` of a complex one throws, since a
#     triangle does not say whether it is symmetric or Hermitian);
#   * any other matrix must be Hermitian by value (`cholesky`), or Hermitian
#     or complex symmetric by value (`ldlt`, as LinearAlgebra's
#     `bunchkaufman`); it is never reinterpreted from one triangle.
function _fact_sym_source(A::AbstractMatrix, uplo, name::Symbol)
    upu = _parse_uplo(uplo) === :U
    T = eltype(A)
    k = _kind(A)
    (k === :sym || k === :psym) && return _sym_source(A, uplo)
    if k === :tri || k === :ptri
        T <: Real ||
            name === :cholesky ||
            throw(
                ArgumentError(
                    "Jabr.$name of a complex triangular view is ambiguous; wrap the " *
                    "matrix with `Jabr.hermitian(A, uplo)` or `Jabr.symmetric(A, uplo)`",
                ),
            )
        if k === :tri
            _, u, t, _ = _tri_expr(A, :U)
            up = (t == 'T' || t == 'C') ? u !== :U : u === :U
        else
            P, cj = _pk_parts(A)
            _, _, upst, tr, _, _ = _pk_args(P, cj)
            up = tr ? !upst : upst
        end
        return A, up, true
    end
    _dense_is_herm(A) && return A, upu, true
    name !== :cholesky && T <: Complex && _dense_is_sym(A) && return A, upu, false
    return _throw_dense_not_sym(A, name)
end

@inline function _sym_read(P::AbstractMatrix, i::Int, j::Int, upper::Bool, herm::Bool)
    if (upper ? i <= j : i >= j)
        v = P[i, j]
    else
        v = P[j, i]
        herm && (v = conj(v))
    end
    if i == j && herm
        v = _proj_real(v)
    end
    return v
end

function _copy_lower_sym!(
    F::AbstractMatrix{T}, P::AbstractMatrix, upper::Bool, herm::Bool
) where {T}
    n = size(F, 1)
    if F isa AbstractLayoutMatrix && isbitstype(T) && P isa AbstractMatrix{T}
        _f_copy_sym_lower!(F, P, upper, herm, Val(true))
        return F
    end
    @inbounds for j in 1:n
        for i in 1:(j - 1)
            F[i, j] = zero(T)
        end
        for i in j:n
            F[i, j] = _sym_read(P, i, j, upper, herm)
        end
    end
    return F
end

# Copies columns [j0, j1) of the m-row column-major source into F.
@inline function _copy_cols!(
    pF::Ptr{T}, ldF::Int, pA::Ptr{T}, ldA::Int, m::Int, j0::Int, j1::Int
) where {T}
    @inbounds for j in j0:(j1 - 1)
        dst = _fpadd(pF, j * ldF)
        src = _fpadd(pA, j * ldA)
        @simd for i in 0:(m - 1)
            unsafe_store!(dst, unsafe_load(src, i + 1), i + 1)
        end
    end
    return nothing
end

# Large copies into fresh factor storage run on up to `threads` workers, which
# also spreads the first-touch page faults of the new buffer.
const _COPY_PAR_MIN = 1 << 16

function _copy_matrix!(
    F::AbstractMatrix{T}, A::AbstractMatrix, threads::Integer=1
) where {T}
    m, n = size(F)
    if F isa AbstractLayoutMatrix &&
        isbitstype(T) &&
        (A isa AbstractLayoutMatrix{T,ColMajor} || A isa Matrix{T})
        ldF = F.ld
        ldA = A isa Matrix ? size(A, 1) : A.ld
        nw = if widemul(m, n) >= _COPY_PAR_MIN
            clamp(min(Int(threads), Threads.nthreads()), 1, n)
        else
            1
        end
        GC.@preserve F A begin
            pF = pointer(F)
            pA = pointer(A)
            if nw <= 1
                _copy_cols!(pF, ldF, pA, ldA, m, 0, n)
            else
                JuliaBlas3._run_parallel_workers(
                    nw,
                    t -> _copy_cols!(pF, ldF, pA, ldA, m, (t * n) ÷ nw, ((t + 1) * n) ÷ nw),
                )
            end
        end
        return F
    end
    @inbounds for j in 1:n, i in 1:m
        F[i, j] = A[i, j]
    end
    return F
end

# Overflow-safe Euclidean norm of a column segment `x[r1:r2]` in a matrix `X`.
function _column_norm(X::AbstractMatrix, r1::Int, r2::Int, col::Int)
    T = eltype(X)
    R = _real_type(T)
    scale = zero(R)
    sumsq = zero(R)
    @inbounds for i in r1:r2
        a = abs(X[i, col])
        if !iszero(a)
            if iszero(scale)
                scale = a
                sumsq = one(R)
            elseif a > scale
                q = scale / a
                sumsq = sumsq * (q * q) + one(R)
                scale = a
            else
                q = a / scale
                sumsq += q * q
            end
        end
    end
    return iszero(scale) ? zero(R) : scale * sqrt(sumsq)
end

# ---------------------------------------------------------------------------
# Factor types and accessors
# ---------------------------------------------------------------------------

struct CholeskyFactor{T,M<:AbstractLayoutMatrix{T}} <: AbstractDenseFactorization{T}
    data::M
    info::Int
    uplo::Symbol
end

function CholeskyFactor(data::M, info::Int=0) where {T,M<:AbstractLayoutMatrix{T}}
    return CholeskyFactor{T,M}(data, info, :L)
end

Base.size(F::CholeskyFactor) = size(F.data)
Base.size(F::CholeskyFactor, d::Integer) = size(F.data, d)
Base.eltype(::CholeskyFactor{T}) where {T} = T
Base.eltype(::Type{<:CholeskyFactor{T}}) where {T} = T
Base.getproperty(F::CholeskyFactor, s::Symbol) =
    if s === :L
        lower(getfield(F, :data))
    elseif s === :U
        adjoint(lower(getfield(F, :data)))
    elseif s === :factors
        getfield(F, :data)
    else
        getfield(F, s)
    end
function Base.propertynames(::CholeskyFactor, private::Bool=false)
    return if private
        (:data, :info, :uplo, :L, :U, :factors)
    else
        (:L, :U, :uplo, :info, :factors)
    end
end

struct LDLTFactor{T,M<:AbstractLayoutMatrix{T}} <: AbstractDenseFactorization{T}
    Lmat::M
    Ddiag::Vector{T}
    Dsub::Vector{T}
    p::Vector{Int}
    block2::Vector{Bool}
    info::Int
    uplo::Symbol
    herm::Bool
    # Bunch-Kaufman pivoting: a failed pivot then means a singular matrix
    # (the whole pivot column is zero); without pivoting it does not.
    pivoted::Bool
end
function LDLTFactor(
    L::M,
    Ddiag::Vector{T},
    Dsub::Vector{T},
    p::Vector{Int},
    block2::Vector{Bool},
    info::Int,
    uplo::Symbol,
    herm::Bool=true,
) where {T,M<:AbstractLayoutMatrix{T}}
    return LDLTFactor{T,M}(L, Ddiag, Dsub, p, block2, info, uplo, herm, true)
end
Base.size(F::LDLTFactor) = size(F.Lmat)
Base.size(F::LDLTFactor, d::Integer) = size(F.Lmat, d)
Base.eltype(::LDLTFactor{T}) where {T} = T
Base.eltype(::Type{<:LDLTFactor{T}}) where {T} = T
function _ldlt_dense_D(F::LDLTFactor{T}) where {T}
    n = size(F, 1)
    D = _family_alloc(F.Lmat, T, ColMajor, n, n)
    _f_ldlt_fill_dense_D!(D, F.Ddiag, F.Dsub, F.block2, F.herm)
    return D
end
Base.getproperty(F::LDLTFactor, s::Symbol) =
    if s === :L
        unitlower(getfield(F, :Lmat))
    elseif s === :D || s === :Dmat
        _ldlt_dense_D(F)
    elseif s === :Lmat
        getfield(F, :Lmat)
    elseif s === :p
        getfield(F, :p)
    elseif s === :block2
        getfield(F, :block2)
    else
        getfield(F, s)
    end
function Base.propertynames(::LDLTFactor, private::Bool=false)
    return if private
        (:Lmat, :Ddiag, :Dsub, :Dmat, :p, :block2, :info, :uplo, :herm, :pivoted)
    else
        (:L, :D, :p, :block2, :uplo, :info, :herm)
    end
end

struct LUFactor{T,M<:AbstractLayoutMatrix{T}} <: AbstractDenseFactorization{T}
    data::M
    p::Vector{Int}
    ipiv::Vector{Int}
    m::Int
    n::Int
    info::Int
end
Base.size(F::LUFactor) = (F.m, F.n)
Base.size(F::LUFactor, d::Integer) =
    if d == 1
        F.m
    elseif d == 2
        F.n
    else
        1
    end
Base.eltype(::LUFactor{T}) where {T} = T
Base.eltype(::Type{<:LUFactor{T}}) where {T} = T
function Base.getproperty(F::LUFactor, s::Symbol)
    if s === :L
        m, n = getfield(F, :m), getfield(F, :n)
        k = min(m, n)
        if m == n
            return unitlower(getfield(F, :data))
        end
        T = eltype(F)
        M = typeof(getfield(F, :data))
        L = _family_alloc(getfield(F, :data), T, ColMajor, m, k)
        @inbounds for j in 1:k
            L[j, j] = one(T)
            for i in (j + 1):m
                L[i, j] = getfield(F, :data)[i, j]
            end
            for i in 1:(j - 1)
                L[i, j] = zero(T)
            end
        end
        return L
    elseif s === :U
        m, n = getfield(F, :m), getfield(F, :n)
        k = min(m, n)
        if m == n
            return upper(getfield(F, :data))
        end
        T = eltype(F)
        U = _family_alloc(getfield(F, :data), T, ColMajor, k, n)
        @inbounds for j in 1:n
            for i in 1:min(j, k)
                U[i, j] = getfield(F, :data)[i, j]
            end
            for i in (j + 1):k
                U[i, j] = zero(T)
            end
        end
        return U
    elseif s === :factors
        return getfield(F, :data)
    end
    return getfield(F, s)
end
function Base.propertynames(::LUFactor, private::Bool=false)
    return if private
        (:data, :p, :ipiv, :m, :n, :info)
    else
        (:L, :U, :p, :ipiv, :factors, :info)
    end
end

struct QRFactor{T,M<:AbstractLayoutMatrix{T}} <: AbstractDenseFactorization{T}
    data::M
    tau::Vector{T}
    p::Vector{Int}
    m::Int
    n::Int
    full::Bool
    pivoted::Bool
    info::Int
end
Base.size(F::QRFactor) = (F.m, F.n)
Base.size(F::QRFactor, d::Integer) =
    if d == 1
        F.m
    elseif d == 2
        F.n
    else
        1
    end
Base.eltype(::QRFactor{T}) where {T} = T
Base.eltype(::Type{<:QRFactor{T}}) where {T} = T

function _qr_R_matrix(F::QRFactor)
    m, n, k = F.m, F.n, min(F.m, F.n)
    rows = F.full ? m : k
    R = _family_alloc(F.data, eltype(F), ColMajor, rows, n)
    T = eltype(F)
    @inbounds for j in 1:n
        for i in 1:rows
            R[i, j] = (i <= j && i <= k) ? F.data[i, j] : zero(T)
        end
    end
    return R
end

# The first `ncols` columns of the full m x m Q (H_1 ... H_k applied to the
# leading columns of the identity). The thin Q forms only its k columns: a
# full m x m intermediate would need O(m^2) memory for a tall, skinny matrix.
function _qr_Q_cols(F::QRFactor, ncols::Int)
    T = eltype(F)
    m, n = F.m, F.n
    k = min(m, n)
    Q = _family_alloc(F.data, T, ColMajor, m, ncols)
    @inbounds for j in 1:ncols, i in 1:m
        Q[i, j] = i == j ? one(T) : zero(T)
    end
    for idx in k:-1:1
        tau = F.tau[idx]
        iszero(tau) && continue
        # Columns before idx are still identity columns with zeros in rows
        # idx:m, which H_idx leaves unchanged.
        @inbounds for col in min(idx, ncols + 1):ncols
            s = Q[idx, col]
            for r in (idx + 1):m
                s += conj(F.data[r, idx]) * Q[r, col]
            end
            w = tau * s
            Q[idx, col] -= w
            for r in (idx + 1):m
                Q[r, col] -= w * F.data[r, idx]
            end
        end
    end
    return Q
end

_qr_Q_full_matrix(F::QRFactor) = _qr_Q_cols(F, F.m)
_qr_Q_thin_matrix(F::QRFactor) = _qr_Q_cols(F, min(F.m, F.n))

# Backwards-compatible internal name: full Q.
_qr_Q_matrix(F::QRFactor) = _qr_Q_full_matrix(F)

function Base.getproperty(F::QRFactor, s::Symbol)
    if s === :Q
        return F.full ? _qr_Q_full_matrix(F) : _qr_Q_thin_matrix(F)
    elseif s === :R
        return _qr_R_matrix(F)
    elseif s === :factors
        return getfield(F, :data)
    elseif s === :perm
        return getfield(F, :p)
    end
    return getfield(F, s)
end
function Base.propertynames(::QRFactor, private::Bool=false)
    return if private
        (:data, :tau, :p, :m, :n, :full, :pivoted, :info)
    else
        (:Q, :R, :factors, :tau, :p, :perm, :full, :pivoted, :info)
    end
end

# LQ is represented by the QR of the adjoint.  A = L * Q with L lower
# trapezoidal (m x n) and Q unitary (n x n).
struct LQFactor{T,M<:AbstractLayoutMatrix{T}} <: AbstractDenseFactorization{T}
    qr::QRFactor{T,M}
    m::Int
    n::Int
end
Base.size(F::LQFactor) = (F.m, F.n)
Base.size(F::LQFactor, d::Integer) =
    if d == 1
        F.m
    elseif d == 2
        F.n
    else
        1
    end
Base.eltype(::LQFactor{T}) where {T} = T
Base.eltype(::Type{<:LQFactor{T}}) where {T} = T

function _lq_L_matrix(F::LQFactor)
    T = eltype(F)
    m, n = F.m, F.n
    qr = F.qr
    # L = adjoint(R_t), where A' = Q_t R_t.  For m <= n, R_t is m x m and L
    # is m x m lower triangular; for m > n, R_t is n x m and L is m x n.
    R = _qr_R_matrix(qr)
    lrows, lcols = size(R, 2), size(R, 1)
    L = _family_alloc(qr.data, T, ColMajor, lrows, lcols)
    @inbounds for j in 1:lcols, i in 1:lrows
        L[i, j] = conj(R[j, i])
    end
    return L
end

function _lq_Q_matrix(F::LQFactor)
    qr = F.qr
    T = eltype(F)
    m, n = F.m, F.n
    # For m <= n, Q is the first m rows of Q_t' (m x n), the adjoint of the
    # first m columns of the full n x n Q_t of A' (formed without the n x n
    # intermediate).  For m > n, R_t' has n columns and Q is the full n x n
    # unitary factor.
    qrows = m <= n ? m : n
    qcols = n
    Qfull = _qr_Q_cols(qr, qrows)
    Q = _family_alloc(qr.data, T, ColMajor, qrows, qcols)
    @inbounds for j in 1:qcols, i in 1:qrows
        Q[i, j] = conj(Qfull[j, i])
    end
    return Q
end

function Base.getproperty(F::LQFactor, s::Symbol)
    if s === :L
        return _lq_L_matrix(F)
    elseif s === :Q
        return _lq_Q_matrix(F)
    elseif s === :qr
        return getfield(F, :qr)
    elseif s === :p || s === :perm
        return getfield(F, :qr).p
    elseif s === :tau
        return getfield(F, :qr).tau
    elseif s === :info
        return getfield(F, :qr).info
    elseif s === :factors
        return getfield(F, :qr).factors
    end
    return getfield(F, s)
end
function Base.propertynames(::LQFactor, private::Bool=false)
    return private ? (:qr, :m, :n) : (:L, :Q, :p, :perm, :tau, :info, :factors, :qr)
end

# ---------------------------------------------------------------------------
# Reconstruction and factor solves
# ---------------------------------------------------------------------------

function Base.Matrix(F::CholeskyFactor{T}) where {T}
    L = lower(F.data)
    n = size(F, 1)
    out = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        s = zero(T)
        for k in 1:min(i, j)
            v = (i >= k && j >= k) ? L[i, k] * conj(L[j, k]) : zero(T)
            s += v
        end
        out[i, j] = s
    end
    return out
end

function Base.Matrix(F::LDLTFactor{T}) where {T}
    n = size(F, 1)
    L = F.Lmat
    D = _ldlt_dense_D(F)
    herm = F.herm
    LD = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        s = zero(T)
        for l in 1:n
            v = (i == l) ? one(T) : (i > l ? L[i, l] : zero(T))
            s = muladd(v, D[l, j], s)
        end
        LD[i, j] = s
    end
    B = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        s = zero(T)
        for l in 1:n
            v = (j == l) ? one(T) : (j > l ? L[j, l] : zero(T))
            s = muladd(LD[i, l], _adj_scalar(v, herm), s)
        end
        B[i, j] = s
    end
    out = Matrix{T}(undef, n, n)
    @inbounds for i in 1:n, j in 1:n
        out[F.p[i], F.p[j]] = B[i, j]
    end
    return out
end

function Base.Matrix(F::LUFactor{T}) where {T}
    m, n = F.m, F.n
    k = min(m, n)
    X = Matrix{T}(undef, m, n)
    L = F.L
    U = F.U
    @inbounds for j in 1:n, i in 1:m
        s = zero(T)
        for l in 1:k
            s = muladd(L[i, l], U[l, j], s)
        end
        X[i, j] = s
    end
    # LU[i,:] = A[p[i],:] => A[p[i],:] = X[i,:]
    out = Matrix{T}(undef, m, n)
    @inbounds for i in 1:m
        for j in 1:n
            out[F.p[i], j] = X[i, j]
        end
    end
    return out
end

function Base.Matrix(F::QRFactor{T}) where {T}
    m, n = F.m, F.n
    Q = F.full ? _qr_Q_full_matrix(F) : _qr_Q_thin_matrix(F)
    R = _qr_R_matrix(F)
    X = Matrix(Q) * Matrix(R) # size m x n
    out = Matrix{T}(undef, m, n)
    if F.pivoted
        @inbounds for i in 1:m, j in 1:n
            out[i, F.p[j]] = X[i, j]
        end
    else
        copyto!(out, X)
    end
    return out
end

function Base.Matrix(F::LQFactor{T}) where {T}
    L = Matrix(_lq_L_matrix(F))
    Q = Matrix(_lq_Q_matrix(F))
    return L * Q
end

# Mutating/factor solve helpers.
function _factor_rhs_matrix(F, B::AbstractVecOrMat)
    T = eltype(F)
    R = B isa AbstractVector ? 1 : size(B, 2)
    M = Matrix{T}(undef, size(B, 1), R)
    @inbounds for j in 1:R
        for i in 1:size(B, 1)
            M[i, j] = B isa AbstractVector ? B[i] : B[i, j]
        end
    end
    return M
end

function _factor_rhs_layout(F, M::Matrix{T}) where {T}
    R = _family_alloc(_factor_storage(F), T, ColMajor, size(M, 1), size(M, 2))
    @inbounds for j in 1:size(M, 2), i in 1:size(M, 1)
        R[i, j] = M[i, j]
    end
    return R
end

function _chol_solve_matrix(F::CholeskyFactor, Bmat::Matrix{T}, threads, ws) where {T}
    X = _factor_rhs_layout(F, Bmat)
    m, nrhs = size(X)
    # X <- L \ X, then X <- L' \ X (L is stored in the lower triangle of F.data)
    # Use the layout triangular kernels (Julia BLAS for Jabr.Julia, Zig BLAS for
    # Jabr.Zig).
    trsm!(F.data, X; side=:L, uplo=:L, transa=:N, diag=:N, threads=threads, ws=ws)
    trsm!(F.data, X; side=:L, uplo=:L, transa=:C, diag=:N, threads=threads, ws=ws)
    out = Matrix{T}(undef, m, nrhs)
    @inbounds for j in 1:nrhs, i in 1:m
        out[i, j] = X[i, j]
    end
    return out
end

function _lu_solve_matrix(F::LUFactor, Bmat::Matrix{T}, threads, ws) where {T}
    m, n = F.m, F.n
    m == n || throw(DimensionMismatch("LU solve requires a square factor, got $(m)×$(n)"))
    X = _factor_rhs_layout(F, Bmat)
    # Apply row permutation: X <- P * B (pivots in F.p / F.ipiv).
    if m > 1
        @inbounds for k in 1:min(m, n)
            p = F.ipiv[k]
            if p != k
                for j in 1:size(X, 2)
                    X[k, j], X[p, j] = X[p, j], X[k, j]
                end
            end
        end
    end
    trsm!(F.data, X; side=:L, uplo=:L, transa=:N, diag=:U, threads=threads, ws=ws)
    trsm!(F.data, X; side=:L, uplo=:U, transa=:N, diag=:N, threads=threads, ws=ws)
    out = Matrix{T}(undef, m, size(X, 2))
    @inbounds for j in 1:size(X, 2), i in 1:m
        out[i, j] = X[i, j]
    end
    return out
end

function _ldlt_solve_matrix(F::LDLTFactor, Bmat::Matrix{T}, threads, ws) where {T}
    n = size(F, 1)
    X = _factor_rhs_layout(F, Bmat)
    # Permute RHS: X <- B[p, :].
    if F.p != collect(1:n)
        Y = _family_alloc(F.Lmat, T, ColMajor, n, size(X, 2))
        @inbounds for j in 1:size(X, 2), i in 1:n
            Y[i, j] = X[F.p[i], j]
        end
        X = Y
    end
    # L Y = B_perm (unit lower)
    trsm!(F.Lmat, X; side=:L, uplo=:L, transa=:N, diag=:U, threads=threads, ws=ws)
    # D Z = Y (1x1/2x2 blocks)
    herm = F.herm
    @inbounds for j in 1:size(X, 2)
        k = 1
        while k <= n
            if F.block2[k]
                a = F.Ddiag[k]
                c = F.Ddiag[k + 1]
                b = F.Dsub[k]
                bbar = _adj_scalar(b, herm)
                y1 = X[k, j]
                y2 = X[k + 1, j]
                if iszero(b)
                    (iszero(a) || iszero(c)) && throw(SingularException(k))
                    X[k, j] = y1 / a
                    X[k + 1, j] = y2 / c
                else
                    # Scaled 2x2 solve (LAPACK xSYTRS): never forms
                    # det = a*c - |b|^2, whose |b|^2 over/underflows.
                    pp = a / b
                    qq = c / bbar
                    tden = pp * qq - one(T)
                    iszero(tden) && throw(SingularException(k))
                    t = inv(tden)
                    # Divide the RHS by b first, as xSYTRS does, so q*y
                    # cannot overflow before the division.
                    X[k, j] = t * (qq * (y1 / b) - y2 / b)
                    X[k + 1, j] = t * (pp * (y2 / bbar) - y1 / bbar)
                end
                k += 2
            else
                d = F.Ddiag[k]
                iszero(d) && throw(SingularException(k))
                X[k, j] = X[k, j] / d
                k += 1
            end
        end
    end
    # L^H Z = W (Hermitian) or L^T Z = W (complex symmetric)
    trsm!(
        F.Lmat, X; side=:L, uplo=:L, transa=herm ? :C : :T, diag=:U, threads=threads, ws=ws
    )
    out = Matrix{T}(undef, n, size(X, 2))
    if F.p != collect(1:n)
        @inbounds for j in 1:size(X, 2), i in 1:n
            out[F.p[i], j] = X[i, j]
        end
    else
        @inbounds for j in 1:size(X, 2), i in 1:n
            out[i, j] = X[i, j]
        end
    end
    return out
end

# Rank used by a tall QR solve. Pivoted QR sorts |R[i,i]| non-increasingly,
# so the rank is the number of leading pivots above the
# `LinearAlgebra.rank`-style tolerance min(m, n)·eps·|R[1,1]| (NaN pivots
# count, so NaN input gives NaN). Without pivoting the diagonal says nothing
# about the numerical rank; an exactly zero pivot is singular, as for
# LinearAlgebra's QR (a triangular solve would return Inf/NaN).
function _qr_solve_rank(F::QRFactor)
    n = F.n
    if F.pivoted
        n == 0 && return 0
        tol = min(F.m, n) * eps(real(eltype(F))) * abs(F.data[1, 1])
        @inbounds for i in 1:n
            abs(F.data[i, i]) <= tol && return i - 1
        end
    else
        @inbounds for i in 1:n
            iszero(F.data[i, i]) && throw(SingularException(i))
        end
    end
    return n
end

function _qr_solve_matrix(F::QRFactor, Bmat::Matrix{T}, threads, ws) where {T}
    m, n = F.m, F.n
    m >= n || throw(DimensionMismatch("QR solve requires rows >= columns, got $(m)×$(n)"))
    nrhs = size(Bmat, 2)
    # Work in the factor's family so the triangular solve uses the matching
    # BLAS backend for Zig-family factors.
    X = _factor_rhs_layout(F, Bmat)
    k = min(m, n)
    # Apply Q^H = H_k ... H_1 to the RHS (H_i = I - tau_i v_i v_i^H).
    @inbounds for idx in 1:k
        tau = F.tau[idx]
        iszero(tau) && continue
        for col in 1:nrhs
            s = X[idx, col]
            for r in (idx + 1):m
                s += conj(F.data[r, idx]) * X[r, col]
            end
            w = tau * s
            X[idx, col] -= w
            for r in (idx + 1):m
                X[r, col] -= w * F.data[r, idx]
            end
        end
    end
    r = _qr_solve_rank(F)
    if r < n
        # Numerically rank-deficient pivoted QR (as LinearAlgebra's
        # `QRPivoted`): the minimum-norm least-squares solution from the
        # leading r rows of R, R[1:r, :] y = (Q^H B)[1:r, :], through the LQ
        # factorization of R[1:r, :] (a complete orthogonal decomposition).
        Y = if r == 0
            zeros(T, n, nrhs)
        else
            R1 = _family_alloc(F.data, T, ColMajor, r, n)
            C = Matrix{T}(undef, r, nrhs)
            @inbounds for j in 1:n, i in 1:r
                R1[i, j] = i <= j ? F.data[i, j] : zero(T)
            end
            @inbounds for j in 1:nrhs, i in 1:r
                C[i, j] = X[i, j]
            end
            _lq_solve_matrix(lq(R1; threads=threads, ws=ws), C, threads, ws)
        end
    else
        # Back-substitute R(1:n,1:n) Y = (Q^H B)[1:n,:] using the upper view.
        Y = _family_alloc(F.data, T, ColMajor, n, nrhs)
        @inbounds for j in 1:nrhs, i in 1:n
            Y[i, j] = X[i, j]
        end
        Rview = view(F.data, 1:n, 1:n)
        trsm!(Rview, Y; side=:L, uplo=:U, transa=:N, diag=:N, threads=threads, ws=ws)
    end
    out = Matrix{T}(undef, n, nrhs)
    # Unpermute columns: A[:, p] = Q R => x[p] = y.
    if F.pivoted
        @inbounds for j in 1:nrhs, i in 1:n
            out[F.p[i], j] = Y[i, j]
        end
    else
        @inbounds for j in 1:nrhs, i in 1:n
            out[i, j] = Y[i, j]
        end
    end
    return out
end

function _lq_solve_matrix(F::LQFactor, Bmat::Matrix{T}, threads, ws) where {T}
    m, n = F.m, F.n
    m <= n || throw(DimensionMismatch("LQ solve requires rows <= columns, got $(m)×$(n)"))
    nrhs = size(Bmat, 2)
    # A = L11 Q with L11 m x m lower triangular and Q m x n orthonormal rows
    # (the first m rows of Q_t').  Solve L11 y = b, then x = Q' y.
    L = _lq_L_matrix(F)
    L11 = size(L) == (m, m) ? L : view(L, 1:m, 1:m)
    # An exactly zero pivot is singular, as for LinearAlgebra's LQ (the
    # triangular solve would return Inf/NaN).
    @inbounds for i in 1:m
        iszero(L11[i, i]) && throw(SingularException(i))
    end
    Y = _family_alloc(F.qr.data, T, ColMajor, m, nrhs)
    @inbounds for j in 1:nrhs, i in 1:m
        Y[i, j] = Bmat[i, j]
    end
    trsm!(L11, Y; side=:L, uplo=:L, transa=:N, diag=:N, threads=threads, ws=ws)
    qr = F.qr
    k = min(qr.m, qr.n) # = m when m <= n
    Z = _family_alloc(F.qr.data, T, ColMajor, n, nrhs)
    @inbounds for j in 1:nrhs
        for i in 1:m
            Z[i, j] = Y[i, j]
        end
        for i in (m + 1):n
            Z[i, j] = zero(T)
        end
    end
    @inbounds for idx in k:-1:1
        tau = qr.tau[idx]
        iszero(tau) && continue
        for col in 1:nrhs
            s = Z[idx, col]
            for r in (idx + 1):n
                s += conj(qr.data[r, idx]) * Z[r, col]
            end
            w = tau * s
            Z[idx, col] -= w
            for r in (idx + 1):n
                Z[r, col] -= w * qr.data[r, idx]
            end
        end
    end
    out = Matrix{T}(undef, n, nrhs)
    @inbounds for j in 1:nrhs, i in 1:n
        out[i, j] = Z[i, j]
    end
    return out
end

# Factor generic solve entry points.
function _factor_solve_matrix(
    F::AbstractDenseFactorization{T}, Bmat::Matrix{T}, threads, ws
) where {T}
    if F isa CholeskyFactor
        return _chol_solve_matrix(F, Bmat, threads, ws)
    elseif F isa LDLTFactor
        return _ldlt_solve_matrix(F, Bmat, threads, ws)
    elseif F isa LUFactor
        return _lu_solve_matrix(F, Bmat, threads, ws)
    elseif F isa QRFactor
        return _qr_solve_matrix(F, Bmat, threads, ws)
    else
        return _lq_solve_matrix(F, Bmat, threads, ws)
    end
end

_factor_storage(F::LQFactor) = F.qr.data
_factor_storage(F::AbstractDenseFactorization) = F isa LDLTFactor ? F.Lmat : F.data

function _factor_solve(
    F::AbstractDenseFactorization,
    B::AbstractVecOrMat;
    threads::Integer=_default_threads(),
    ws=nothing,
)
    T = eltype(F)
    eltype(B) == T || throw(
        ArgumentError(
            "factor and RHS must have the same element type (got $T and $(eltype(B)))"
        ),
    )
    n = size(F, 1)
    # Check dimensions according to factor type.
    if F isa LQFactor
        size(B, 1) == F.m ||
            throw(DimensionMismatch("RHS has $(size(B, 1)) rows; expected $(F.m)"))
    elseif F isa QRFactor
        size(B, 1) == F.m ||
            throw(DimensionMismatch("RHS has $(size(B, 1)) rows; expected $(F.m)"))
    else
        size(B, 1) == n ||
            throw(DimensionMismatch("RHS has $(size(B, 1)) rows; expected $n"))
    end
    # A factorization built with `check=false` that failed holds a partial
    # factor: solving with it gives finite garbage (Cholesky) or Inf/NaN, so
    # refuse instead of returning a silently wrong solution.
    if F isa CholeskyFactor || F isa LUFactor || F isa LDLTFactor
        info = getfield(F, :info)
        info == 0 ||
            throw(F isa CholeskyFactor ? PosDefException(info) : SingularException(info))
    end
    _check_zig_args(_factor_storage(F), B)
    w = _dense_factor_workspace(_factor_storage(F), T, ws, threads)
    Bmat = _factor_rhs_matrix(F, B)
    X = _factor_solve_matrix(F, Bmat, threads, w)
    # A Zig factorization gives Zig results (the solution buffer, no copy).
    if _is_zig_dense(_factor_storage(F))
        return B isa AbstractVector ? Zig.LayoutVector(vec(X)) : Zig.ColMajorMatrix(X)
    end
    if B isa AbstractVector
        return vec(X)
    else
        return X
    end
end

Base.:\(F::AbstractDenseFactorization, B::AbstractVecOrMat) = _factor_solve(F, B)
function Base.:\(
    F::AbstractDenseFactorization, B::AbstractVecOrMat, ::Val{threads}
) where {threads}
    return _factor_solve(F, B; threads=threads)
end

function ldiv!(F::AbstractDenseFactorization, B::AbstractVecOrMat; kwargs...)
    X = _factor_solve(F, B; kwargs...)
    # As in LinearAlgebra, a least-squares solution (tall QR) fills the
    # leading rows of B; a solution longer than B (wide LQ) cannot fit.
    size(X, 1) <= size(B, 1) && size(X, 2) == size(B, 2) || throw(
        DimensionMismatch(
            "ldiv!: solution has size $(size(X)) but B has size $(size(B)); use F \\ B"
        ),
    )
    if size(X) == size(B)
        copyto!(B, X)
    elseif B isa AbstractVector
        copyto!(B, 1, X, 1, length(X))
    else
        copyto!(view(B, 1:size(X, 1), :), X)
    end
    return B
end

function ldiv!(
    Y::AbstractVecOrMat, F::AbstractDenseFactorization, B::AbstractVecOrMat; kwargs...
)
    _check_zig_args(Y, _factor_storage(F), B)
    X = _factor_solve(F, B; kwargs...)
    size(Y) == size(X) || throw(DimensionMismatch("output and solution sizes differ"))
    copyto!(Y, X)
    return Y
end

# Convenience accessors.
#
# `_det_parts(F)` returns `(vals, s)` with `det(F) == s * prod(vals)`: the
# pivot terms and the permutation/reflection sign.  `det` multiplies them;
# `logabsdet`/`logdet` sum their logarithms so they do not overflow.
function _perm_parity(p::AbstractVector{Int}, n::Int)
    seen = falses(n)
    parity = 0
    @inbounds for i in 1:n
        seen[i] && continue
        j = i
        len = 0
        while !seen[j]
            seen[j] = true
            j = p[j]
            len += 1
        end
        parity += len - 1
    end
    return parity
end

function _det_parts(F::CholeskyFactor)
    L = F.data
    n = size(F, 1)
    vals = Vector{eltype(F)}(undef, 2n)
    @inbounds for i in 1:n
        vals[2i - 1] = vals[2i] = L[i, i]
    end
    return vals, one(eltype(F))
end
function _det_parts(F::LUFactor)
    m, n = F.m, F.n
    m == n || throw(DimensionMismatch("det requires a square LU factor"))
    vals = eltype(F)[F.data[i, i] for i in 1:n]
    s = isodd(_perm_parity(F.p, n)) ? -one(eltype(F)) : one(eltype(F))
    return vals, s
end
function _det_parts(F::LDLTFactor)
    n = size(F, 1)
    vals = eltype(F)[]
    k = 1
    @inbounds while k <= n
        if F.block2[k]
            a = F.Ddiag[k]
            c = F.Ddiag[k + 1]
            b = F.Dsub[k]
            # det of the 2x2 block = b*bbar*((a/b)*(c/bbar) - 1): keep the
            # factors separate so logabsdet does not square b.
            bbar = _adj_scalar(b, F.herm)
            if iszero(b)
                push!(vals, a, c)
            else
                pq1 = (a / b) * (c / bbar) - one(eltype(F))
                if F.herm
                    # |b|^2 and p*q are real for a Hermitian block: keep
                    # det/logabsdet exactly real.
                    ab = convert(eltype(F), abs(b))
                    push!(vals, ab, ab, convert(eltype(F), real(pq1)))
                else
                    push!(vals, b, bbar, pq1)
                end
            end
            k += 2
        else
            push!(vals, F.Ddiag[k])
            k += 1
        end
    end
    return vals, one(eltype(F))
end
function _det_parts(F::QRFactor)
    m, n = F.m, F.n
    m == n || throw(DimensionMismatch("det requires a square QR factor"))
    vals = eltype(F)[F.data[i, i] for i in 1:n]
    s = one(eltype(F))
    @inbounds for i in 1:n
        iszero(F.tau[i]) || (s = -s)
    end
    F.pivoted && isodd(_perm_parity(F.p, n)) && (s = -s)
    return vals, s
end
function _det_parts(F::LQFactor)
    m, n = F.m, F.n
    m == n || throw(DimensionMismatch("det requires a square LQ factor"))
    L = _lq_L_matrix(F)
    vals = eltype(F)[L[i, i] for i in 1:n]
    # parity of Q_t reflectors
    s = one(eltype(F))
    qr = F.qr
    for i in 1:n
        iszero(qr.tau[i]) || (s = -s)
    end
    return vals, s
end

# A failed Cholesky (or unpivoted LDLT) factor is a partial factorization of
# a matrix that may well be nonsingular: its pivots do not give the
# determinant, so refuse instead of returning a wrong value. A failed LU or
# Bunch-Kaufman factor has an exactly zero pivot column, i.e. a singular
# matrix, and its determinant 0 (logabsdet -Inf) is correct, as in
# LinearAlgebra.
function _check_det_factor(F::AbstractDenseFactorization)
    if F isa CholeskyFactor
        info = getfield(F, :info)
        info == 0 || throw(PosDefException(info))
    elseif F isa LDLTFactor && !getfield(F, :pivoted)
        info = getfield(F, :info)
        info == 0 || throw(
            ArgumentError(
                "det of a failed unpivoted LDLT factor (zero pivot $info) is undefined: " *
                "the matrix need not be singular; use pivot=true",
            ),
        )
    end
    return nothing
end

function _factor_det(F::AbstractDenseFactorization)
    _check_det_factor(F)
    vals, s = _det_parts(F)
    d = one(eltype(F))
    for v in vals
        d *= v
    end
    return d * s
end

function _factor_logabsdet(F::AbstractDenseFactorization)
    _check_det_factor(F)
    vals, s = _det_parts(F)
    R = _real_type(eltype(F))
    la = zero(float(R))
    for v in vals
        la += log(abs(v))
        s *= sign(v)
    end
    return la, s
end
"""
    Jabr.det(F::AbstractDenseFactorization)

Determinant of the matrix represented by a dense factorization `F`
(Cholesky, LDLT, LU, QR or LQ), including permutation/reflection signs.
"""
function det(F::AbstractDenseFactorization)
    return _factor_det(F)
end
"""
    Jabr.logabsdet(F::AbstractDenseFactorization) -> (logabs, sign)

Logarithm of the absolute determinant and the determinant sign/phase.
Computed from the logarithms of the pivots, so it does not overflow when
the determinant itself does.
"""
function logabsdet(F::AbstractDenseFactorization)
    return _factor_logabsdet(F)
end
"""
    Jabr.logdet(F::CholeskyFactor)

Logarithm of the determinant of a Cholesky factorization (real for Hermitian
positive-definite input).
"""
function logdet(F::CholeskyFactor)
    la, s = _factor_logabsdet(F)
    # Hermitian positive definite: det is real, so return a real logdet.
    return la + log(real(s))
end

# ---------------------------------------------------------------------------
# Julia implementations
# ---------------------------------------------------------------------------

const _FastFactorFloat = Union{Float32,Float64,ComplexF32,ComplexF64}

function _jl_cholesky_generic!(
    F::AbstractMatrix{T}, check::Bool, threads::Integer, ws=nothing
) where {T}
    n = size(F, 1)
    info = 0
    n == 0 && return info
    R = _real_type(T)
    nb = 64
    j = 1
    while j <= n
        jb = min(nb, n - j + 1)
        j2 = j + jb - 1
        @inbounds for k in j:j2
            d = real(F[k, k])
            for q in j:(k - 1)
                v = F[k, q]
                d -= real(abs2(v))
            end
            if !(d > zero(R))  # also flags NaN, like the Zig family
                info == 0 && (info = k)
                if check
                    throw(PosDefException(k))
                end
                d = abs(d)
            end
            piv = convert(T, sqrt(d))
            F[k, k] = piv
            if k < j2
                for i in (k + 1):j2
                    s = F[i, k]
                    for q in j:(k - 1)
                        s -= F[i, q] * conj(F[k, q])
                    end
                    F[i, k] = s / piv
                end
            end
        end
        if j2 < n
            A21 = view(F, (j2 + 1):n, j:j2)
            L11 = view(F, j:j2, j:j2)
            trsm!(L11, A21; side=:R, uplo=:L, transa=:C, diag=:N, threads=threads, ws=ws)
            A22 = view(F, (j2 + 1):n, (j2 + 1):n)
            if T <: Complex
                herk!(A22, A21, -one(R), one(R); uplo=:L, threads=threads, ws=ws)
            else
                syrk!(A22, A21, -one(T), one(T); uplo=:L, threads=threads, ws=ws)
            end
        end
        j = j2 + 1
    end
    return info
end

# Below this many multiply-adds, recursive Cholesky TRSM/HERK updates run
# serially.
const _F_CHOL_SERIAL_WORK = 1 << 19

function _jl_chol_rec!(
    F::AbstractMatrix{T},
    base::Ptr{T},
    ld::Int,
    lo::Int,
    hi::Int,
    herm::Bool,
    check::Bool,
    threads::Integer,
    ws,
    info::Ref{Int},
) where {T}
    n = hi - lo + 1
    n <= 0 && return nothing
    if n <= _f_chol_leaf_fast(T)
        ppanel = _fpadd(base, (lo - 1) + (lo - 1) * ld)
        pinfo = _f_chol_leaf!(ppanel, ld, n, check, herm)
        if pinfo != 0
            ginfo = lo - 1 + pinfo
            info[] == 0 && (info[] = ginfo)
            if check
                throw(PosDefException(ginfo))
            end
        end
        return nothing
    end
    mid = lo + (n >> 1) - 1
    _jl_chol_rec!(F, base, ld, lo, mid, herm, check, threads, ws, info)
    L11 = view(F, lo:mid, lo:mid)
    A21 = view(F, (mid + 1):hi, lo:mid)
    # Small off-diagonal updates near the leaves cost less than a worker
    # wake-up; run them serially.
    w = mid - lo + 1
    ut = widemul(hi - mid, w) * w ÷ 2 < _F_CHOL_SERIAL_WORK ? 1 : threads
    trsm!(L11, A21; side=:R, uplo=:L, transa=:C, diag=:N, threads=ut, ws=ws)
    A22 = view(F, (mid + 1):hi, (mid + 1):hi)
    R = _real_type(T)
    if herm
        herk!(A22, A21, -one(R), one(R); uplo=:L, threads=ut, ws=ws)
    else
        syrk!(A22, A21, -one(T), one(T); uplo=:L, threads=ut, ws=ws)
    end
    _jl_chol_rec!(F, base, ld, mid + 1, hi, herm, check, threads, ws, info)
    return nothing
end

function _jl_cholesky_fast!(
    F::AbstractMatrix{T}, check::Bool, threads::Integer, ws=nothing
) where {T}
    n = size(F, 1)
    info = Ref(0)
    n == 0 && return 0
    p = pointer(F)
    ld = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    herm = T <: Complex
    if ws isa JuliaBlas3.Workspace{T}
        nt = JuliaBlas3._resolve_threads(ws, threads)
        if _f_tchol_use(T, n, nt)
            tinfo = GC.@preserve F _f_cholesky_tiled!(T, p, ld, n, nt, ws)
            check && tinfo != 0 && throw(PosDefException(tinfo))
            return tinfo
        end
    end
    GC.@preserve F begin
        _jl_chol_rec!(F, p, ld, 1, n, herm, check, threads, ws, info)
    end
    return info[]
end

function _jl_cholesky!(
    F::AbstractMatrix{T}, check::Bool, threads::Integer, ws=nothing
) where {T}
    if T <: _FastFactorFloat
        return _jl_cholesky_fast!(F, check, threads, ws)
    end
    return _jl_cholesky_generic!(F, check, threads, ws)
end

function _jl_ldlt_unpivoted!(
    F::AbstractMatrix{T},
    Ddiag::Vector{T},
    check::Bool,
    threads::Integer,
    ws=nothing,
    herm::Bool=true,
) where {T}
    n = size(F, 1)
    info = 0
    n == 0 && return info
    fill!(Ddiag, zero(T))
    nb = n <= 32 ? n : 32
    j = 1
    while j <= n
        jb = min(nb, n - j + 1)
        j2 = j + jb - 1
        # Factor diagonal block (unit lower L, diagonal D).
        @inbounds for k in j:j2
            d = F[k, k]
            for q in j:(k - 1)
                d -= F[k, q] * Ddiag[q] * _adj_scalar(F[k, q], herm)
            end
            herm && (d = convert(T, real(d)))
            if iszero(d) || isnan(d)  # NaN pivots are singular on every path
                info == 0 && (info = k)
                if check
                    throw(SingularException(k))
                end
            end
            Ddiag[k] = d
            if k < j2
                for i in (k + 1):j2
                    s = F[i, k]
                    for q in j:(k - 1)
                        s -= F[i, q] * Ddiag[q] * _adj_scalar(F[k, q], herm)
                    end
                    F[i, k] = iszero(d) ? zero(T) : s / d
                end
            end
        end
        if j2 < n
            A21 = view(F, (j2 + 1):n, j:j2)
            L11 = view(F, j:j2, j:j2)
            trsm!(
                L11,
                A21;
                side=:R,
                uplo=:L,
                transa=herm ? :C : :T,
                diag=:U,
                threads=threads,
                ws=ws,
            )
            @inbounds for k in j:j2
                dk = Ddiag[k]
                if !iszero(dk) && _f_tiny(_f_absmax(dk))
                    # inv(dk) would overflow for a subnormal pivot: divide.
                    for i in (j2 + 1):n
                        A21[i - j2, k - j + 1] /= dk
                    end
                else
                    invd = iszero(dk) ? zero(T) : inv(dk)
                    for i in (j2 + 1):n
                        A21[i - j2, k - j + 1] *= invd
                    end
                end
            end
            A22 = view(F, (j2 + 1):n, (j2 + 1):n)
            n2 = n - j2
            W = _factor_alloc_like(F, T, n2, jb)
            @inbounds for c in 1:jb
                dk = Ddiag[j + c - 1]
                for r in 1:n2
                    W[r, c] = A21[r, c] * dk
                end
            end
            gemm!(
                A22,
                W,
                herm ? adjoint(A21) : transpose(A21),
                -one(T),
                one(T);
                threads=threads,
                ws=ws,
            )
            @inbounds for c in 1:n2, r in 1:(c - 1)
                A22[r, c] = zero(T)
            end
        end
        j = j2 + 1
    end
    return info
end

# Helper: symmetric permutation swap of positions p and q within the
# trailing full block k:n of F (rows and columns k:n).
function _sym_swap_trailing!(F::AbstractMatrix, p::Int, q::Int, k::Int, n::Int)
    p == q && return nothing
    @inbounds begin
        for j in k:n
            F[p, j], F[q, j] = F[q, j], F[p, j]
        end
        for i in k:n
            F[i, p], F[i, q] = F[i, q], F[i, p]
        end
    end
    return nothing
end

function _jl_ldlt_bk!(
    F::AbstractMatrix{T},
    D::AbstractMatrix{T},
    perm::Vector{Int},
    block2::Vector{Bool},
    P::AbstractMatrix,
    upper::Bool,
    herm::Bool,
    check::Bool,
    threads::Integer,
    ws=nothing,
) where {T}
    if T <: _FastFactorFloat
        return _f_ldlt_bk_blocked!(F, D, perm, block2, P, upper, herm, check, threads, ws)
    end
    return _jl_ldlt_bk_generic!(F, D, perm, block2, P, upper, herm, check, threads, ws)
end

# Right-looking dense Bunch-Kaufman LDLT (1x1 and 2x2 pivots).  The trailing
# Schur complement is maintained in the output matrix and updated with rank-1/
# rank-2 GEMM updates, so only O(n) pivot scans remain outside BLAS.
function _jl_ldlt_bk_generic!(
    F::AbstractMatrix{T},
    D::AbstractMatrix{T},
    perm::Vector{Int},
    block2::Vector{Bool},
    P::AbstractMatrix,
    upper::Bool,
    herm::Bool,
    check::Bool,
    threads::Integer,
    ws=nothing,
) where {T}
    n = size(F, 1)
    R = _real_type(T)
    alpha_bk = convert(R, (1 + sqrt(17.0)) / 8)
    @inbounds for j in 1:n, i in 1:n
        D[i, j] = zero(T)
    end
    fill!(block2, false)
    @inbounds for j in 1:n, i in 1:n
        F[i, j] = _sym_read(P, i, j, upper, herm)
    end
    perm .= 1:n
    info = 0
    k = 1
    while k <= n
        xkk = F[k, k]
        herm && (xkk = convert(T, real(xkk)))
        absakk = abs(xkk)
        # Largest off-diagonal magnitude in column k below the diagonal.
        r = 0
        rmax = zero(R)
        @inbounds for i in (k + 1):n
            t = abs(F[i, k])
            if t > rmax
                rmax = t
                r = i
            end
        end
        need_2x2 = false
        if r != 0 && (iszero(absakk) || absakk < alpha_bk * rmax)
            # Column r of the current trailing Schur complement.
            rowmax = zero(R)
            @inbounds for i in (k + 1):n
                i == r && continue
                t = abs(F[i, r])
                t > rowmax && (rowmax = t)
            end
            # |F[k, r]| == |F[r, k]| == rmax; include it in the row maximum as
            # in the full-row Bunch-Kaufman test.
            rmax > rowmax && (rowmax = rmax)
            yrr = F[r, r]
            herm && (yrr = convert(T, real(yrr)))
            if rowmax > zero(R) &&
                !iszero(absakk) &&
                absakk >= alpha_bk * rmax * (rmax / rowmax)
                need_2x2 = false
            elseif abs(yrr) >= alpha_bk * rowmax
                # 1x1 pivot at position r: swap positions k and r.
                _sym_swap_trailing!(F, k, r, k, n)
                perm[k], perm[r] = perm[r], perm[k]
                @inbounds for j in 1:(k - 1)
                    F[k, j], F[r, j] = F[r, j], F[k, j]
                end
                need_2x2 = false
            else
                need_2x2 = true
            end
        end
        if !need_2x2
            d = F[k, k]
            herm && (d = convert(T, real(d)))
            if iszero(d) || isnan(d)  # a NaN pivot is singular (LAPACK xSYTF2)
                info == 0 && (info = k)
                if check
                    throw(SingularException(k))
                end
                D[k, k] = zero(T)
                @inbounds for i in 1:(k - 1)
                    F[i, k] = zero(T)
                end
                F[k, k] = one(T)
                @inbounds for i in (k + 1):n
                    F[i, k] = zero(T)
                end
                k += 1
                continue
            end
            D[k, k] = d
            @inbounds for i in (k + 1):n
                F[i, k] = F[i, k] / d
            end
            @inbounds for i in 1:(k - 1)
                F[i, k] = zero(T)
            end
            F[k, k] = one(T)
            if k < n
                Lcol = view(F, (k + 1):n, k:k)
                A22 = view(F, (k + 1):n, (k + 1):n)
                if herm
                    gemm!(A22, Lcol, adjoint(Lcol), -d, one(T); threads=threads, ws=ws)
                else
                    gemm!(A22, Lcol, transpose(Lcol), -d, one(T); threads=threads, ws=ws)
                end
            end
            k += 1
        else
            if r != k + 1
                _sym_swap_trailing!(F, k + 1, r, k, n)
                perm[k + 1], perm[r] = perm[r], perm[k + 1]
                @inbounds for j in 1:(k - 1)
                    F[k + 1, j], F[r, j] = F[r, j], F[k + 1, j]
                end
            end
            a = F[k, k]
            herm && (a = convert(T, real(a)))
            b = F[k + 1, k]
            c = F[k + 1, k + 1]
            herm && (c = convert(T, real(c)))
            bbar = _adj_scalar(b, herm)
            # LAPACK xSYTF2's scaled form: with p = a/b, q = c/bbar and
            # t = 1/(p*q - 1), [l1 l2] * [a bbar; b c] = [xi yi] gives
            # l1 = t*(q*xi/b - yi/bbar), l2 = t*(p*yi/bbar - xi/b), without
            # forming det = a*c - |b|^2 (|b|^2 over/underflows).
            bzero = iszero(b)
            pp = bzero ? zero(T) : a / b
            qq = bzero ? zero(T) : c / bbar
            tden = pp * qq - one(T)
            det0 = bzero ? a * c : tden
            if iszero(det0) || isnan(det0)  # a NaN 2x2 block is singular too
                info == 0 && (info = k)
                if check
                    throw(SingularException(k))
                end
            end
            t = iszero(det0) ? zero(T) : inv(tden)
            D[k, k] = a
            D[k + 1, k + 1] = c
            D[k + 1, k] = b
            D[k, k + 1] = bbar
            block2[k] = true
            @inbounds for i in (k + 2):n
                xi = F[i, k]
                yi = F[i, k + 1]
                if bzero
                    F[i, k] = iszero(a) ? zero(T) : xi / a
                    F[i, k + 1] = iszero(c) ? zero(T) : yi / c
                elseif iszero(det0)
                    F[i, k] = zero(T)
                    F[i, k + 1] = zero(T)
                else
                    F[i, k] = t * (qq * xi / b - yi / bbar)
                    F[i, k + 1] = t * (pp * yi / bbar - xi / b)
                end
            end
            @inbounds for i in 1:(k - 1)
                F[i, k] = zero(T)
                F[i, k + 1] = zero(T)
            end
            F[k, k] = one(T)
            F[k + 1, k] = zero(T)
            F[k + 1, k + 1] = one(T)
            F[k, k + 1] = zero(T)
            if k + 2 <= n
                n2 = n - (k + 1)
                Lblk = view(F, (k + 2):n, k:(k + 1))
                W = _factor_alloc_like(F, T, n2, 2)
                @inbounds for rr in 1:n2
                    l1 = Lblk[rr, 1]
                    l2 = Lblk[rr, 2]
                    W[rr, 1] = l1 * a + l2 * b
                    W[rr, 2] = l1 * bbar + l2 * c
                end
                A22 = view(F, (k + 2):n, (k + 2):n)
                if herm
                    gemm!(A22, W, adjoint(Lblk), -one(T), one(T); threads=threads, ws=ws)
                else
                    gemm!(A22, W, transpose(Lblk), -one(T), one(T); threads=threads, ws=ws)
                end
            end
            k += 2
        end
    end
    return info
end

# Recursive LU with partial pivoting (square or rectangular).
function _jl_lu_fast!(
    F::AbstractMatrix{T},
    p::Vector{Int},
    ipiv::Vector{Int},
    check::Bool,
    threads::Integer,
    ws=nothing,
) where {T}
    m, n = size(F)
    kmax = min(m, n)
    info = Ref(0)
    fill!(ipiv, 0)
    p .= 1:m
    kmax == 0 && return 0
    base = pointer(F)
    ld = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    blocksize = _f_lu_blocksize(m, n)
    # The fully recursive Toledo-style split keeps row interchanges and
    # triangular solves balanced across the whole matrix; on the subview of a
    # padded factor buffer it also outperforms an outer blocked panel loop at
    # every benchmarked size.
    GC.@preserve F begin
        if kmax <= _f_lu_threshold()
            _f_lu_base!(base, ld, ipiv, 1, 1, m, n, check, info)
        else
            _f_lu_rec!(F, base, ld, ipiv, 1, 1, m, n, blocksize, check, info, threads, ws)
        end
    end
    @inbounds for k in 1:kmax
        pv = ipiv[k]
        p[k], p[pv] = p[pv], p[k]
    end
    return info[]
end

function _jl_lu!(
    F::AbstractMatrix{T},
    p::Vector{Int},
    ipiv::Vector{Int},
    check::Bool,
    threads::Integer,
    ws=nothing,
) where {T}
    m, n = size(F)
    if T <: _FastFactorFloat
        return _jl_lu_fast!(F, p, ipiv, check, threads, ws)
    end
    return _jl_lu_generic!(F, p, ipiv, check, threads, ws)
end

# Scale the multipliers F[k+1:m, k] by the (nonzero) pivot F[k, k].
function _lu_scale_col!(F::AbstractMatrix, k::Int, m::Int)
    @inbounds begin
        pk = F[k, k]
        if _f_tiny(_f_absmax(pk))
            # inv(pk) would overflow for a subnormal pivot: divide.
            for i in (k + 1):m
                F[i, k] /= pk
            end
        else
            invp = inv(pk)
            for i in (k + 1):m
                F[i, k] *= invp
            end
        end
    end
    return nothing
end

function _jl_lu_generic!(
    F::AbstractMatrix{T},
    p::Vector{Int},
    ipiv::Vector{Int},
    check::Bool,
    threads::Integer,
    ws=nothing,
) where {T}
    m, n = size(F)
    kmax = min(m, n)
    info = 0
    fill!(ipiv, 0)
    p .= 1:m
    (m == 0 || n == 0) && return info
    nb = kmax <= 64 ? kmax : 64
    j = 1
    while j <= kmax
        jb = min(nb, kmax - j + 1)
        j2 = j + jb - 1
        # Factor panel columns j:j2 with partial pivoting; row swaps apply to
        # all columns 1:n; panel trailing updates are applied within panel.
        for k in j:j2
            # Pivot search in column k, rows k:m, by |re| + |im| like
            # LAPACK's i?amax (and the fast path); a NaN never wins.
            piv = k
            amax = _f_abs1(F[k, k])
            @inbounds for i in (k + 1):m
                a = _f_abs1(F[i, k])
                if a > amax
                    amax = a
                    piv = i
                end
            end
            ipiv[k] = piv
            if piv != k
                @inbounds for c in 1:n
                    F[k, c], F[piv, c] = F[piv, c], F[k, c]
                end
                p[k], p[piv] = p[piv], p[k]
            end
            if iszero(F[k, k])
                info == 0 && (info = k)
                if check
                    throw(SingularException(k))
                end
                # As LAPACK getf2: the column below is left unscaled (it is
                # zero, or NaN, which then propagates through the updates
                # below instead of being dropped).
            else
                _lu_scale_col!(F, k, m)
            end
            # Update remaining panel columns k+1:j2 (rank-1, small panel)
            if k < j2
                @inbounds for c in (k + 1):j2
                    ukc = F[k, c]
                    iszero(ukc) && continue
                    for i in (k + 1):m
                        F[i, c] -= F[i, k] * ukc
                    end
                end
            end
        end
        if j2 < n
            # Trailing columns: U12 <- L11^{-1} * A12 (unit lower L11)
            top = view(F, j:j2, (j2 + 1):n)
            L11 = view(F, j:j2, j:j2)
            if j2 <= m
                trsm!(
                    L11, top; side=:L, uplo=:L, transa=:N, diag=:U, threads=threads, ws=ws
                )
            end
            # A22 -= L21 * U12
            if j2 < m
                A21 = view(F, (j2 + 1):m, j:j2)
                A22 = view(F, (j2 + 1):m, (j2 + 1):n)
                gemm!(A22, A21, top, -one(T), one(T); threads=threads, ws=ws)
            end
        end
        j = j2 + 1
    end
    return info
end

# Householder construction in a column of F (rows k:m, column col).
function _householder_col!(F::AbstractMatrix{T}, k::Int, m::Int, col::Int) where {T}
    R = _real_type(T)
    nrm = _column_norm(F, k, m, col)
    alpha = F[k, col]
    if iszero(nrm)
        F[k, col] = zero(T)
        return zero(T)
    end
    aabs = abs(alpha)
    sigma = if iszero(aabs)
        convert(T, -nrm)
    else
        -(alpha / aabs) * convert(T, nrm)
    end
    beta = alpha - sigma
    @inbounds for i in (k + 1):m
        F[i, col] = F[i, col] / beta
    end
    @inbounds F[k, col] = sigma
    tr = (nrm + aabs) / nrm
    return convert(T, tr)
end

function _apply_reflector_col!(
    F::AbstractMatrix{T}, k::Int, m::Int, vcol::Int, tau::T, col::Int
) where {T}
    iszero(tau) && return nothing
    @inbounds begin
        s = F[k, col]
        for i in (k + 1):m
            s += conj(F[i, vcol]) * F[i, col]
        end
        w = tau * s
        F[k, col] -= w
        for i in (k + 1):m
            F[i, col] -= w * F[i, vcol]
        end
    end
    return nothing
end

# Unblocked Householder QR (optionally column-pivoted).
function _jl_qr_unblocked_generic!(
    F::AbstractMatrix{T}, tau::Vector{T}, p::Vector{Int}, pivot::Bool, threads::Integer
) where {T}
    m, n = size(F)
    k = min(m, n)
    p .= 1:n
    for j in 1:k
        if pivot
            best = j
            bestn = _column_norm(F, j, m, j)
            # A NaN norm never wins a comparison: seed below every real norm
            # (as the fast path does) so a NaN column does not keep the pivot.
            bestn isa AbstractFloat && isnan(bestn) && (bestn = oftype(bestn, -Inf))
            @inbounds for c in (j + 1):n
                cn = _column_norm(F, j, m, c)
                if cn > bestn
                    bestn = cn
                    best = c
                end
            end
            if best != j
                @inbounds for i in 1:m
                    F[i, j], F[i, best] = F[i, best], F[i, j]
                end
                p[j], p[best] = p[best], p[j]
            end
        end
        tau[j] = _householder_col!(F, j, m, j)
        if j < n
            for c in (j + 1):n
                _apply_reflector_col!(F, j, m, j, tau[j], c)
            end
        end
    end
    return 0
end

function _jl_qr_unblocked!(
    F::AbstractMatrix{T}, tau::Vector{T}, p::Vector{Int}, pivot::Bool, threads::Integer
) where {T}
    # Fast float types use _f_qr_pivoted_blocked!/_jl_qr_blocked! instead.
    return _jl_qr_unblocked_generic!(F, tau, p, pivot, threads)
end

# Blocked compact-WY Householder QR (unpivoted).  Column pivoting uses the
# unblocked rank-revealing path above; this path is the default fast path.
function _jl_qr_blocked_generic!(
    F::AbstractMatrix{T}, tau::Vector{T}, p::Vector{Int}, threads::Integer, ws=nothing
) where {T}
    m, n = size(F)
    k = min(m, n)
    p .= 1:n
    nb = 32
    j = 1
    while j <= k
        j2 = min(j + nb - 1, k)
        ib = j2 - j + 1
        for col in j:j2
            tau[col] = _householder_col!(F, col, m, col)
            for c in (col + 1):j2
                _apply_reflector_col!(F, col, m, col, tau[col], c)
            end
        end
        if j2 < n
            pheight = m - j + 1
            V = _factor_alloc_like(F, T, pheight, ib)
            @inbounds for c in 1:ib
                for r in 1:pheight
                    V[r, c] = zero(T)
                end
                V[c, c] = one(T)
                for r in (c + 1):pheight
                    V[r, c] = F[j + r - 1, j + c - 1]
                end
            end
            Tmat = _factor_alloc_like(F, T, ib, ib)
            @inbounds for c in 1:ib, r in 1:ib
                Tmat[r, c] = zero(T)
            end
            d = Vector{T}(undef, max(ib - 1, 0))
            @inbounds for i in 1:ib
                ti = tau[j + i - 1]
                Tmat[i, i] = ti
                if i > 1
                    for q in 1:(i - 1)
                        acc = zero(T)
                        for r in max(q, 1):pheight
                            acc += conj(V[r, q]) * V[r, i]
                        end
                        d[q] = acc
                    end
                    for r in 1:(i - 1)
                        acc = zero(T)
                        for q in r:(i - 1)
                            acc += Tmat[r, q] * d[q]
                        end
                        Tmat[r, i] = -ti * acc
                    end
                end
            end
            C = view(F, j:m, (j2 + 1):n)
            ncol = n - j2
            W = _factor_alloc_like(F, T, ib, ncol)
            Z = _factor_alloc_like(F, T, ib, ncol)
            gemm!(W, adjoint(V), C, one(T), zero(T); threads=threads, ws=ws)
            gemm!(Z, adjoint(Tmat), W, one(T), zero(T); threads=threads, ws=ws)
            gemm!(C, V, Z, -one(T), one(T); threads=threads, ws=ws)
        end
        j = j2 + 1
    end
    return 0
end

function _jl_qr_blocked_fast!(
    F::AbstractMatrix{T}, tau::Vector{T}, p::Vector{Int}, threads::Integer, ws=nothing
) where {T}
    m, n = size(F)
    k = min(m, n)
    p .= 1:n
    k == 0 && return 0
    base = pointer(F)
    ld = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    nb = max(1, min(_f_nb_qr(T, m, n), k))
    Vmax = _factor_alloc_like(F, T, m, nb)
    Tmax = _factor_alloc_like(F, T, nb, nb)
    Wmax = _factor_alloc_like(F, T, nb, n)
    Zmax = _factor_alloc_like(F, T, nb, n)
    d = Vector{T}(undef, max(nb - 1, 0))
    pV = pointer(Vmax)
    ldV = Vmax isa AbstractLayoutMatrix ? Vmax.ld : stride(Vmax, 2)
    pT = pointer(Tmax)
    ldT = Tmax isa AbstractLayoutMatrix ? Tmax.ld : stride(Tmax, 2)
    GC.@preserve F base Vmax Tmax Wmax Zmax d begin
        j = 1
        while j <= k
            j2 = min(j + nb - 1, k)
            ib = j2 - j + 1
            _f_qr_panel!(base, ld, j, j, m - j + 1, ib, tau)
            if j2 < n
                pheight = m - j + 1
                @inbounds for c in 1:ib
                    colptr = _fpadd(base, (j + c - 2) * ld + (j - 1))
                    vcol = _fpadd(pV, (c - 1) * ldV)
                    for r in 1:(c - 1)
                        _fs!(vcol, r - 1, zero(T))
                    end
                    _fs!(vcol, c - 1, one(T))
                    for r in (c + 1):pheight
                        _fs!(vcol, r - 1, unsafe_load(colptr, r))
                    end
                end
                @inbounds for c in 1:ib
                    tcol = _fpadd(pT, (c - 1) * ldT)
                    for r in 1:ib
                        _fs!(tcol, r - 1, zero(T))
                    end
                end
                @inbounds for i in 1:ib
                    ti = tau[j + i - 1]
                    _fs!(pT, (i - 1) + (i - 1) * ldT, ti)
                    if i > 1
                        vi = _fpadd(pV, (i - 1) * ldV)
                        q = 1
                        while q + 3 <= i - 1
                            r0, r1, r2, r3 = _f_vdot_conj4(
                                T,
                                vi,
                                _fpadd(pV, (q - 1) * ldV),
                                _fpadd(pV, q * ldV),
                                _fpadd(pV, (q + 1) * ldV),
                                _fpadd(pV, (q + 2) * ldV),
                                pheight,
                            )
                            d[q] = conj(r0)
                            d[q + 1] = conj(r1)
                            d[q + 2] = conj(r2)
                            d[q + 3] = conj(r3)
                            q += 4
                        end
                        while q <= i - 1
                            d[q] = _f_vdot_conj(_fpadd(pV, (q - 1) * ldV), vi, pheight)
                            q += 1
                        end
                        for r in 1:(i - 1)
                            acc = zero(T)
                            for q in r:(i - 1)
                                acc += _fg(_fpadd(pT, (r - 1) + (q - 1) * ldT), 0) * d[q]
                            end
                            _fs!(pT, (r - 1) + (i - 1) * ldT, -ti * acc)
                        end
                    end
                end
                V = view(Vmax, 1:pheight, 1:ib)
                Tmat = view(Tmax, 1:ib, 1:ib)
                C = view(F, j:m, (j2 + 1):n)
                ncol = n - j2
                W = view(Wmax, 1:ib, 1:ncol)
                Z = view(Zmax, 1:ib, 1:ncol)
                gemm!(W, adjoint(V), C, one(T), zero(T); threads=threads, ws=ws)
                gemm!(Z, adjoint(Tmat), W, one(T), zero(T); threads=threads, ws=ws)
                gemm!(C, V, Z, -one(T), one(T); threads=threads, ws=ws)
            end
            j = j2 + 1
        end
    end
    return 0
end

function _jl_qr_blocked!(
    F::AbstractMatrix{T}, tau::Vector{T}, p::Vector{Int}, threads::Integer, ws=nothing
) where {T}
    if T <: _FastFactorFloat
        return _jl_qr_blocked_fast!(F, tau, p, threads, ws)
    end
    return _jl_qr_blocked_generic!(F, tau, p, threads, ws)
end

# Zig-family dispatch through the C ABI ------------------------------------

const _ZIG_FACTOR_TAGS = Dict{DataType,String}(T => tag for (T, tag) in Zig._TYPES)
const _ZIG_FACTOR_SYMS = Dict{Tuple{DataType,Symbol},Base.RefValue{Ptr{Cvoid}}}()
const _ZIG_FACTOR_LOCK = ReentrantLock()

@inline function _zig_factor_sym(::Type{T}, name::Symbol) where {T}
    key = (T, name)
    # Read under the lock too: a lock-free `get` can observe the Dict mid-
    # rehash while another task inserts.  The lock is negligible next to a
    # factorization.
    lock(_ZIG_FACTOR_LOCK) do
        r = get!(_ZIG_FACTOR_SYMS, key) do
            Base.RefValue{Ptr{Cvoid}}(C_NULL)
        end
        return Zig._sym(r, name)
    end
end

@inline function _factor_status!(st::Cint, what::String, info::Csize_t=Csize_t(0))
    st == 0 && return Int(info)
    st == 1 && throw(OutOfMemoryError())
    st == 2 && throw(DimensionMismatch("Zig $what: dimension mismatch"))
    st == 3 && throw(ArgumentError("Zig $what: invalid thread count"))
    st == 5 && throw(SingularException(Int(info)))
    st == 6 && throw(PosDefException(Int(info)))
    st == 7 && error("Zig $what: iteration did not converge")
    throw(ArgumentError("Zig $what: invalid argument (status $st)"))
end

# Input descriptor for a Zig factorization.  `P` must be a supported matrix;
# when it is a layout matrix we pass its descriptor directly, otherwise the
# caller has copied it to a Zig.ColMajorMatrix.
@inline function _zig_desc(X::AbstractLayoutMatrix)
    return Zig._desc(X)
end

function _zig_cholesky_factor!(
    F::Zig.ColMajorMatrix{T},
    P::AbstractMatrix,
    upper::Bool,
    herm::Bool,
    check::Bool,
    w::Zig.Workspace{T},
    threads::Integer,
) where {T}
    JuliaBlas3._pool_park!()  # spinning Julia workers would slow libjabr's threads
    tag = _ZIG_FACTOR_TAGS[T]
    fp = _zig_factor_sym(T, Symbol("jabr_", tag, "_cholesky_factor"))
    # Ensure the input is a Zig layout matrix; copy if it is a view/plain
    # matrix in the Zig family path.
    Pin = if P isa Zig.LayoutMatrix
        P
    else
        (S=Zig.ColMajorMatrix{T}(undef, size(P)...); _copy_matrix!(S, P); S)
    end
    info = Ref{Csize_t}(0)
    st = GC.@preserve w F Pin info begin
        da = Ref(_zig_desc(Pin))
        dl = Ref(_zig_desc(F))
        @ccall gc_safe = true $fp(
            w.ptr::Ptr{Cvoid},
            da::Ref{Zig._Mat},
            dl::Ref{Zig._Mat},
            Cint(upper)::Cint,
            Cint(herm)::Cint,
            Cint(check)::Cint,
            Csize_t(threads)::Csize_t,
            info::Ref{Csize_t},
        )::Cint
    end
    return _factor_status!(st, "cholesky_factor", info[])
end

# Hermitian / symmetric check of a Zig layout matrix by value on libjabr's
# pool (no Julia threads): returns `(hermitian, symmetric)`.
# With `F` (Zig column-major, same size) the same pass copies A's lower
# triangle and diagonal into F, ready for an in-place factorization.
function _zig_symmetry(
    A::Zig.LayoutMatrix{T}, w::Zig.Workspace{T}, threads::Integer, F=nothing
) where {T}
    JuliaBlas3._pool_park!()  # spinning Julia workers would slow libjabr's threads
    tag = _ZIG_FACTOR_TAGS[T]
    fp = _zig_factor_sym(T, Symbol("jabr_", tag, "_symmetry_check"))
    h = Ref{Cint}(0)
    s = Ref{Cint}(0)
    st = GC.@preserve w A F h s begin
        da = Ref(_zig_desc(A))
        df = F === nothing ? C_NULL : Ref(_zig_desc(F::Zig.ColMajorMatrix{T}))
        @ccall gc_safe = true $fp(
            w.ptr::Ptr{Cvoid},
            da::Ref{Zig._Mat},
            df::Ptr{Zig._Mat},
            Csize_t(threads)::Csize_t,
            h::Ref{Cint},
            s::Ref{Cint},
        )::Cint
    end
    _factor_status!(st, "symmetry_check")
    return h[] != 0, s[] != 0
end

# `_tight_factor` for Zig factor storage: libjabr moves the columns on its
# own pool, so the Zig family does not depend on Julia threads.
function _zig_tight_factor(
    F::Zig.ColMajorMatrix{T}, w::Zig.Workspace{T}, threads::Integer
) where {T}
    m, n, ld = F.rows, F.cols, F.ld
    ld == m && return F
    JuliaBlas3._pool_park!()
    tag = _ZIG_FACTOR_TAGS[T]
    fp = _zig_factor_sym(T, Symbol("jabr_", tag, "_compact_columns"))
    st = GC.@preserve w F begin
        da = Ref(_zig_desc(F))
        @ccall gc_safe = true $fp(
            w.ptr::Ptr{Cvoid}, da::Ref{Zig._Mat}, Csize_t(threads)::Csize_t
        )::Cint
    end
    _factor_status!(st, "compact_columns")
    return Zig.LayoutMatrix{T,ColMajor}(F.mem, F.offset, m, n, m)
end

function _zig_cholesky_factor_prepared!(
    L::Zig.ColMajorMatrix{T}, herm::Bool, check::Bool, w::Zig.Workspace{T}, threads::Integer
) where {T}
    JuliaBlas3._pool_park!()
    tag = _ZIG_FACTOR_TAGS[T]
    fp = _zig_factor_sym(T, Symbol("jabr_", tag, "_cholesky_factor_prepared"))
    info = Ref{Csize_t}(0)
    st = GC.@preserve w L info begin
        dl = Ref(_zig_desc(L))
        @ccall gc_safe = true $fp(
            w.ptr::Ptr{Cvoid},
            dl::Ref{Zig._Mat},
            Cint(herm)::Cint,
            Cint(check)::Cint,
            Csize_t(threads)::Csize_t,
            info::Ref{Csize_t},
        )::Cint
    end
    return _factor_status!(st, "cholesky_factor", info[])
end

function _zig_cholesky_copy_lower!(
    dst::Zig.ColMajorMatrix{T},
    src::Zig.ColMajorMatrix{T},
    w::Zig.Workspace{T},
    threads::Integer,
) where {T}
    JuliaBlas3._pool_park!()
    tag = _ZIG_FACTOR_TAGS[T]
    fp = _zig_factor_sym(T, Symbol("jabr_", tag, "_cholesky_copy_lower"))
    st = GC.@preserve w dst src begin
        ds = Ref(_zig_desc(src))
        dd = Ref(_zig_desc(dst))
        @ccall gc_safe = true $fp(
            w.ptr::Ptr{Cvoid},
            ds::Ref{Zig._Mat},
            dd::Ref{Zig._Mat},
            Csize_t(threads)::Csize_t,
        )::Cint
    end
    _factor_status!(st, "cholesky_copy_lower")
    return dst
end

function _zig_lu_factor!(
    F::Zig.ColMajorMatrix{T},
    P::AbstractMatrix,
    p::Vector{Int},
    ipiv::Vector{Int},
    check::Bool,
    w::Zig.Workspace{T},
    threads::Integer,
) where {T}
    JuliaBlas3._pool_park!()  # spinning Julia workers would slow libjabr's threads
    tag = _ZIG_FACTOR_TAGS[T]
    fp = _zig_factor_sym(T, Symbol("jabr_", tag, "_lu_factor_1b"))
    Pin = if P isa Zig.LayoutMatrix
        P
    else
        (S=Zig.ColMajorMatrix{T}(undef, size(P)...); _copy_matrix!(S, P); S)
    end
    k = min(size(P)...)
    piv = zeros(Csize_t, k)
    info = Ref{Csize_t}(0)
    st = GC.@preserve w F Pin piv info begin
        da = Ref(_zig_desc(Pin))
        dl = Ref(_zig_desc(F))
        @ccall gc_safe = true $fp(
            w.ptr::Ptr{Cvoid},
            da::Ref{Zig._Mat},
            dl::Ref{Zig._Mat},
            pointer(piv)::Ptr{Csize_t},
            Cint(check)::Cint,
            Csize_t(threads)::Csize_t,
            info::Ref{Csize_t},
        )::Cint
    end
    _factor_status!(st, "lu_factor", info[])
    m = size(P, 1)
    for i in 1:k
        ipiv[i] = Int(piv[i])
    end
    p .= 1:m
    for i in 1:k
        pivrow = ipiv[i]
        (1 <= pivrow <= m) || throw(ArgumentError("Zig lu_factor: invalid pivot $pivrow"))
        p[i], p[pivrow] = p[pivrow], p[i]
    end
    return Int(info[])
end

# Source operand for libjabr's LU/QR: a column-major A is copied into the
# factor storage F here (threaded, see `_copy_matrix!`) and F is passed as
# both input and output, which the native kernels accept and then skip their
# own serial copy; other layouts are passed through for libjabr to copy.
function _zig_factor_source!(
    F::Zig.ColMajorMatrix{T}, A::AbstractMatrix, threads::Integer
) where {T}
    # libjabr copies a Zig layout input into the factor on its own pool.
    (A isa Zig.LayoutMatrix || !(A isa AbstractLayoutMatrix{T,ColMajor})) && return A
    _copy_matrix!(F, A, threads)
    return F
end

function _zig_qr_factor!(
    F::Zig.ColMajorMatrix{T},
    P::AbstractMatrix,
    tau::Vector{T},
    p::Vector{Int},
    pivot::Bool,
    w::Zig.Workspace{T},
    threads::Integer,
) where {T}
    JuliaBlas3._pool_park!()  # spinning Julia workers would slow libjabr's threads
    tag = _ZIG_FACTOR_TAGS[T]
    fp = _zig_factor_sym(T, Symbol("jabr_", tag, "_qr_factor_1b"))
    Pin = if P isa Zig.LayoutMatrix
        P
    else
        (S=Zig.ColMajorMatrix{T}(undef, size(P)...); _copy_matrix!(S, P); S)
    end
    m, n = size(P)
    k = min(m, n)
    piv = zeros(Csize_t, n)
    info = Ref{Csize_t}(0)
    st = GC.@preserve w F Pin tau piv info begin
        da = Ref(_zig_desc(Pin))
        dl = Ref(_zig_desc(F))
        @ccall gc_safe = true $fp(
            w.ptr::Ptr{Cvoid},
            da::Ref{Zig._Mat},
            dl::Ref{Zig._Mat},
            pointer(tau)::Ptr{T},
            pointer(piv)::Ptr{Csize_t},
            Cint(pivot)::Cint,
            Csize_t(threads)::Csize_t,
            info::Ref{Csize_t},
        )::Cint
    end
    _factor_status!(st, "qr_factor", info[])
    for i in 1:n
        p[i] = Int(piv[i])
    end
    return Int(info[])
end

function _zig_ldlt_factor!(
    F::Zig.ColMajorMatrix{T},
    D::Zig.ColMajorMatrix{T},
    P::AbstractMatrix,
    p::Vector{Int},
    block2::Vector{Bool},
    upper::Bool,
    herm::Bool,
    pivot::Bool,
    check::Bool,
    w::Zig.Workspace{T},
    threads::Integer,
) where {T}
    JuliaBlas3._pool_park!()  # spinning Julia workers would slow libjabr's threads
    tag = _ZIG_FACTOR_TAGS[T]
    suffix = pivot ? "_ldlt_factor_1b" : "_ldlt_unpivoted_factor_1b"
    fp = _zig_factor_sym(T, Symbol("jabr_", tag, suffix))
    Pin = if P isa Zig.LayoutMatrix
        P
    else
        (S=Zig.ColMajorMatrix{T}(undef, size(P)...); _copy_matrix!(S, P); S)
    end
    n = size(P, 1)
    perm = zeros(Csize_t, n)
    blk = zeros(UInt8, n)
    info = Ref{Csize_t}(0)
    st = GC.@preserve w F D Pin perm blk info begin
        da = Ref(_zig_desc(Pin))
        dl = Ref(_zig_desc(F))
        dd = Ref(_zig_desc(D))
        @ccall gc_safe = true $fp(
            w.ptr::Ptr{Cvoid},
            da::Ref{Zig._Mat},
            dl::Ref{Zig._Mat},
            dd::Ref{Zig._Mat},
            pointer(perm)::Ptr{Csize_t},
            pointer(blk)::Ptr{UInt8},
            Cint(upper)::Cint,
            Cint(herm)::Cint,
            Cint(check)::Cint,
            Csize_t(threads)::Csize_t,
            info::Ref{Csize_t},
        )::Cint
    end
    _factor_status!(st, "ldlt_factor", info[])
    for i in 1:n
        p[i] = Int(perm[i])
        block2[i] = blk[i] != 0
    end
    return Int(info[])
end

function _zig_ldlt_factor_compact!(
    F::Zig.ColMajorMatrix{T},
    P::AbstractMatrix,
    Ddiag::Vector{T},
    Dsub::Vector{T},
    p::Vector{Int},
    block2::Vector{Bool},
    upper::Bool,
    herm::Bool,
    check::Bool,
    w::Zig.Workspace{T},
    threads::Integer,
) where {T}
    JuliaBlas3._pool_park!()  # spinning Julia workers would slow libjabr's threads
    tag = _ZIG_FACTOR_TAGS[T]
    fp = _zig_factor_sym(T, Symbol("jabr_", tag, "_ldlt_factor_compact_1b"))
    Pin = if P isa Zig.LayoutMatrix
        P
    else
        (S=Zig.ColMajorMatrix{T}(undef, size(P)...); _copy_matrix!(S, P); S)
    end
    n = size(P, 1)
    perm = zeros(Csize_t, n)
    blk = zeros(UInt8, n)
    info = Ref{Csize_t}(0)
    st = GC.@preserve w F P Pin Ddiag Dsub perm blk info begin
        da = Ref(_zig_desc(Pin))
        dl = Ref(_zig_desc(F))
        @ccall gc_safe = true $fp(
            w.ptr::Ptr{Cvoid},
            da::Ref{Zig._Mat},
            dl::Ref{Zig._Mat},
            pointer(Ddiag)::Ptr{T},
            pointer(Dsub)::Ptr{T},
            pointer(perm)::Ptr{Csize_t},
            pointer(blk)::Ptr{UInt8},
            Cint(upper)::Cint,
            Cint(herm)::Cint,
            Cint(check)::Cint,
            Csize_t(threads)::Csize_t,
            info::Ref{Csize_t},
        )::Cint
    end
    _factor_status!(st, "ldlt_factor", info[])
    for i in 1:n
        p[i] = Int(perm[i])
        block2[i] = blk[i] != 0
    end
    return Int(info[])
end

# ---------------------------------------------------------------------------
# Public constructors
# ---------------------------------------------------------------------------

"""
    Jabr.cholesky(A; uplo=:U, check=true, threads=..., ws=nothing) -> CholeskyFactor

Compute the dense Cholesky factorization `A = L*L'` of a Hermitian positive-
definite `A`. A plain matrix must be Hermitian by value (else
`ArgumentError`); wrap it with `Jabr.hermitian(A, uplo)` (or a
`LinearAlgebra` `Hermitian`/`Symmetric`) to use one triangle. A triangular
view uses its stored triangle; a complex symmetric wrapper throws
`ArgumentError`. Integer element types throw `ArgumentError`.  For `Jabr.Julia` matrices
the pure-Julia blocked algorithm on top of the Julia BLAS kernels is used; for
`Jabr.Zig` matrices the native Zig factorization on top of the Zig BLAS kernels
is used.
"""
function cholesky(
    A::AbstractMatrix;
    uplo=:U,
    check::Bool=true,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("cholesky requires a square matrix, got $(size(A))"))
    T = eltype(A)
    n = size(A, 1)
    _check_factor_eltype(T, :cholesky)
    # A plain matrix is checked for Hermitian symmetry in the same threaded
    # pass that copies its lower triangle into a reusable padded scratch
    # buffer; the result is copied into the tight output factor.
    fused = _f_symcc_ok(A)
    if fused
        upper = _parse_uplo(uplo) === :U
        herm = true
        P = A
    else
        P, upper, herm = _fact_sym_source(A, uplo, :cholesky)
    end
    T <: Complex &&
        !herm &&
        throw(
            ArgumentError(
                "cholesky needs a Hermitian matrix; got a complex symmetric (non-Hermitian) one",
            ),
        )
    if _is_zig_dense(A)
        w = _dense_factor_workspace(A, T, ws, threads)
        if fused && n > 0
            S = _chol_scratch_matrix(w, n)
            _zig_symmetry(A, w, threads, S)[1] || _throw_dense_not_sym(A, :cholesky)
            info = _zig_cholesky_factor_prepared!(S, true, check, w, threads)
            info = _chol_check_finite(S, info, check)
            Ft = _factor_alloc_like(A, T, n, n, false)
            _zig_cholesky_copy_lower!(Ft, S, w, threads)
            return CholeskyFactor(Ft, info)
        end
        F = _dense_factor_alloc_like(A, T, n, n)
        Fz = F::Zig.ColMajorMatrix{T}
        if fused
            _zig_symmetry(A, w, threads, Fz)[1] || _throw_dense_not_sym(A, :cholesky)
            P = Fz
            upper = false
        end
        info = _zig_cholesky_factor!(Fz, P, upper, herm, check, w, threads)
        info = _chol_check_finite(Fz, info, check)
        return CholeskyFactor(_zig_tight_factor(Fz, w, threads), info)
    else
        w = _dense_factor_workspace(A, T, ws, threads)
        if fused && n > 0
            S = _chol_scratch_matrix(w, n)
            hok = _f_chol_symcheck_copy!(S, A, true, threads)
            hok || _throw_dense_not_sym(A, :cholesky)
            info = _jl_cholesky!(S, check, threads, w)
            info = _chol_check_finite(S, info, check)
            Ft = _factor_alloc_like(A, T, n, n, false)
            _chol_copy_lower!(Ft, S, threads)
            return CholeskyFactor(Ft, info)
        end
        F = _dense_factor_alloc_like(A, T, n, n)
        if fused
            hok = _f_sym_check_copy!(F, A, upper, true, threads, true)
            hok || _throw_dense_not_sym(A, :cholesky)
        else
            _copy_lower_sym!(F, P, upper, herm)
        end
        info = _jl_cholesky!(F, check, threads, w)
        info = _chol_check_finite(F, info, check)
        return CholeskyFactor(_tight_factor(F, threads), info)
    end
end

# A NaN pivot fails the factorization, but an infinite diagonal entry passes
# the `d > 0` test and yields a "successful" factor with an infinite `L[k,k]`
# (and zero multipliers below it). Report it as a failed pivot instead.
function _chol_check_finite(F::AbstractMatrix, info::Int, check::Bool)
    info == 0 || return info
    @inbounds for k in 1:size(F, 1)
        if !isfinite(F[k, k])
            check && throw(PosDefException(k))
            return k
        end
    end
    return info
end

function cholesky!(
    A::AbstractMatrix;
    uplo=:U,
    check::Bool=true,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    F = cholesky(A; uplo=uplo, check=check, threads=threads, ws=ws)
    n = size(A, 1)
    # Copy the lower factor back into A, zeroing the upper triangle.
    @inbounds for j in 1:n, i in 1:n
        A[i, j] = i >= j ? F.data[i, j] : zero(eltype(A))
    end
    if A isa AbstractLayoutMatrix
        return CholeskyFactor(A, F.info)
    end
    # Plain arrays: wrap column-major storage zero-copy when possible.
    r = _operand(A)
    data = (r !== nothing && !r[2] && r[1] isa AbstractLayoutMatrix) ? r[1] : F.data
    return CholeskyFactor(data, F.info)
end

function _ldlt_compact_from_dense!(
    Ddiag::Vector{T}, Dsub::Vector{T}, D::AbstractMatrix{T}, block2::Vector{Bool}
) where {T}
    n = length(Ddiag)
    i = 1
    @inbounds while i <= n
        if i < n && block2[i]
            Ddiag[i] = D[i, i]
            Ddiag[i + 1] = D[i + 1, i + 1]
            Dsub[i] = D[i + 1, i]
            Dsub[i + 1] = zero(T)
            i += 2
        else
            Ddiag[i] = D[i, i]
            Dsub[i] = zero(T)
            i += 1
        end
    end
    return nothing
end

"""
    Jabr.ldlt(A; uplo=:U, pivot=true, check=true, threads=..., ws=nothing) -> LDLTFactor

Compute a dense LDLᵀ factorization of a symmetric/Hermitian matrix: a
symmetric/Hermitian wrapper, a real triangular view (its stored triangle), or
a plain matrix that is Hermitian or complex symmetric by value (as
`LinearAlgebra.bunchkaufman`; anything else throws `ArgumentError`).  With
`pivot=true` (default) Bunch–Kaufman 1×1/2×2 pivoting is used; with
`pivot=false` an unpivoted diagonal-D factorization is computed.  The factor
satisfies `A[p,p] ≈ L*D*L'` (Hermitian: `L*D*Lᴴ`).
"""
function ldlt(
    A::AbstractMatrix;
    uplo=:U,
    pivot::Bool=true,
    check::Bool=true,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("ldlt requires a square matrix, got $(size(A))"))
    T = eltype(A)
    n = size(A, 1)
    _check_factor_eltype(T, :ldlt)
    L = _dense_factor_alloc_like(A, T, n, n)
    if _f_symcc_ok(A) && _is_zig_dense(A)
        # libjabr checks the symmetry on its own pool and the kernel reads A
        # non-aliased (copying it on that pool too). Triangles that are
        # equal by value make the contiguous lower one as good as the upper.
        hok, sok = _zig_symmetry(A, _dense_factor_workspace(A, T, ws, threads), threads, L)
        (hok || (T <: Complex && sok)) || _throw_dense_not_sym(A, :ldlt)
        herm = hok
        P = L
        upper = false
    elseif _f_symcc_ok(A)
        # One threaded pass checks symmetry and copies the lower triangle
        # with Hermitian conventions into L, which both families then factor
        # in place; a complex symmetric (non-Hermitian) matrix is copied
        # again by the kernel.
        upper = _parse_uplo(uplo) === :U
        hok = _f_sym_check_copy!(L, A, upper, true, threads, false)
        if hok
            herm = true
            P = L
            upper = false
        elseif T <: Complex && _f_sym_check_copy!(nothing, A, upper, false, threads, false)
            herm = false
            P = A
        else
            _throw_dense_not_sym(A, :ldlt)
        end
    else
        P, upper, herm = _fact_sym_source(A, uplo, :ldlt)
    end
    Ddiag = Vector{T}(undef, n)
    Dsub = Vector{T}(undef, n)
    p = collect(1:n)
    block2 = Vector{Bool}(falses(n))
    if _is_zig_dense(A)
        Lz = L::Zig.ColMajorMatrix{T}
        w = _dense_factor_workspace(A, T, ws, threads)
        if pivot && T <: _FastFactorFloat
            info = _zig_ldlt_factor_compact!(
                Lz, P, Ddiag, Dsub, p, block2, upper, herm, check, w, threads
            )
        else
            Dz = _dense_factor_alloc_like(A, T, n, n)::Zig.ColMajorMatrix{T}
            info = _zig_ldlt_factor!(
                Lz, Dz, P, p, block2, upper, herm, pivot, check, w, threads
            )
            _ldlt_compact_from_dense!(Ddiag, Dsub, Dz, block2)
        end
        return LDLTFactor(
            _zig_tight_factor(Lz, w, threads), Ddiag, Dsub, p, block2, info, :L, herm, pivot
        )
    else
        w = _dense_factor_workspace(A, T, ws, threads)
        if pivot
            if T <: _FastFactorFloat
                info = _f_ldlt_bk_blocked_compact!(
                    L, Ddiag, Dsub, p, block2, P, upper, herm, check, threads, w
                )
            else
                D = _dense_factor_alloc_like(A, T, n, n)
                info = _jl_ldlt_bk!(L, D, p, block2, P, upper, herm, check, threads, w)
                _ldlt_compact_from_dense!(Ddiag, Dsub, D, block2)
            end
        else
            # Fill strict lower L storage from the selected triangle.
            @inbounds for j in 1:n
                for i in 1:(j - 1)
                    L[i, j] = zero(T)
                end
                for i in j:n
                    L[i, j] = _sym_read(P, i, j, upper, herm)
                end
            end
            info = _jl_ldlt_unpivoted!(L, Ddiag, check, threads, w, herm)
            @inbounds for i in 1:n
                L[i, i] = one(T)
                Dsub[i] = zero(T)
                if herm
                    Ddiag[i] = convert(T, real(Ddiag[i]))
                end
                for j in (i + 1):n
                    L[i, j] = zero(T)
                end
            end
        end
        return LDLTFactor(
            _tight_factor(L, threads), Ddiag, Dsub, p, block2, info, :L, herm, pivot
        )
    end
end

function ldlt!(A::AbstractMatrix; kwargs...)
    F = ldlt(A; kwargs...)
    F isa LDLTFactor || throw(
        ArgumentError(
            "ldlt! overwrites a dense matrix with its LDLᵀ factor; $(typeof(A)) " *
            "factors to a $(nameof(typeof(F))), so use ldlt(A) instead",
        ),
    )
    n = size(A, 1)
    @inbounds for j in 1:n, i in 1:n
        A[i, j] = F.Lmat[i, j]
    end
    return F
end

"""
    Jabr.bunchkaufman(A; uplo=:U, check=true, threads=..., ws=nothing) -> LDLTFactor

Bunch–Kaufman pivoted (1×1/2×2) dense LDLᵀ factorization; alias for
`ldlt(A; pivot=true)`. See [`ldlt`](@ref).
"""
function bunchkaufman(
    A::AbstractMatrix;
    uplo=:U,
    check::Bool=true,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    return ldlt(A; uplo=uplo, pivot=true, check=check, threads=threads, ws=ws)
end

"""
    Jabr.lu(A; check=true, threads=..., ws=nothing) -> LUFactor

Dense LU factorization with partial pivoting: `A[p,:] ≈ L*U`, with `L` unit
lower-triangular and `U` upper-triangular.
"""
function lu(
    A::AbstractMatrix; check::Bool=true, threads::Integer=_default_threads(), ws=nothing
)
    m, n = size(A)
    T = eltype(A)
    _check_factor_eltype(T, :lu)
    k = min(m, n)
    F = _dense_factor_alloc_like(A, T, m, n)
    p = collect(1:m)
    ipiv = zeros(Int, k)
    if _is_zig_dense(A)
        Fz = F::Zig.ColMajorMatrix{T}
        w = _dense_factor_workspace(A, T, ws, threads)
        info = _zig_lu_factor!(
            Fz, _zig_factor_source!(Fz, A, threads), p, ipiv, check, w, threads
        )
        return LUFactor(_zig_tight_factor(Fz, w, threads), p, ipiv, m, n, info)
    else
        _copy_matrix!(F, A, threads)
        w = _dense_factor_workspace(A, T, ws, threads)
        info = _jl_lu!(F, p, ipiv, check, threads, w)
        return LUFactor(_tight_factor(F, threads), p, ipiv, m, n, info)
    end
end

function lu!(A::AbstractMatrix; kwargs...)
    F = lu(A; kwargs...)
    F isa LUFactor || throw(
        ArgumentError(
            "lu! overwrites a dense matrix with its LU factors; $(typeof(A)) " *
            "factors to a $(nameof(typeof(F))), so use lu(A) instead",
        ),
    )
    m, n = size(A)
    @inbounds for j in 1:n, i in 1:m
        A[i, j] = F.data[i, j]
    end
    return F
end

"""
    Jabr.qr(A; full=false, pivot=false, threads=..., ws=nothing) -> QRFactor

Dense Householder QR factorization `A[:,p] ≈ Q*R`.  With `pivot=true` column
pivoting (Businger–Golub) is used; otherwise the columns stay in their natural
order.  `full=true` exposes a full-size `R` and `Q` accessor.

`F \\ B` for a tall or square `A` is the least-squares solution. An exactly zero
pivot of an unpivoted factorization throws `SingularException`; a pivoted one
treats pivots with `|R[i,i]| ≤ min(m, n)·eps(real(T))·|R[1,1]|` as zero and
returns the minimum-norm least-squares solution (as `LinearAlgebra`'s
`QRPivoted`).
"""
function qr(
    A::AbstractMatrix;
    full::Bool=false,
    pivot=false,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    m, n = size(A)
    T = eltype(A)
    _check_factor_eltype(T, :qr)
    k = min(m, n)
    F = _dense_factor_alloc_like(A, T, m, n)
    tau = zeros(T, k)
    p = collect(1:n)
    # Any other value (a typo, `Val(true)`, LinearAlgebra's `ColumnNorm()`)
    # is an error rather than a silent unpivoted factorization.
    pivoted =
        pivot === true ||
        pivot === :column ||
        pivot === :column_pivoting ||
        pivot === :rank_revealing ||
        pivot === :column_pivot
    pivoted ||
        pivot === false ||
        throw(
            ArgumentError(
                "qr: pivot must be true, false, :column, :column_pivot, " *
                ":column_pivoting or :rank_revealing, got $(repr(pivot))",
            ),
        )
    if _is_zig_dense(A)
        Fz = F::Zig.ColMajorMatrix{T}
        w = _dense_factor_workspace(A, T, ws, threads)
        info = _zig_qr_factor!(
            Fz, _zig_factor_source!(Fz, A, threads), tau, p, pivoted, w, threads
        )
        return QRFactor(
            _zig_tight_factor(Fz, w, threads), tau, p, m, n, full, pivoted, info
        )
    else
        _copy_matrix!(F, A, threads)
        w = _dense_factor_workspace(A, T, ws, threads)
        if pivoted
            if T <: _FastFactorFloat
                _f_qr_pivoted_blocked!(F, tau, p, threads, w)
                info = 0
            else
                info = _jl_qr_unblocked!(F, tau, p, true, threads)
            end
        else
            info = _jl_qr_blocked!(F, tau, p, threads, w)
        end
        return QRFactor(_tight_factor(F, threads), tau, p, m, n, full, pivoted, info)
    end
end

function qr!(A::AbstractMatrix; kwargs...)
    F = qr(A; kwargs...)::QRFactor
    m, n = size(A)
    @inbounds for j in 1:n, i in 1:m
        A[i, j] = F.factors[i, j]
    end
    return F
end

"""
    Jabr.lq(A; threads=..., ws=nothing) -> LQFactor

Dense LQ factorization `A ≈ L*Q` computed from the QR factorization of the
adjoint.  `L` is lower trapezoidal and `Q` is unitary.
"""
# At[i, j] = conj(A[j, i]) for At columns [j0, j1): A is read eight rows at a
# time (one cache line of each column in a 64-column block) and each At
# column is written contiguously, so neither operand needs more than a few
# lines per cache set live (a power-of-two leading dimension maps every
# column of A to the same set).
function _dense_adjoint_copy_cols!(
    pAt::Ptr{T}, ldAt::Int, pA::Ptr{T}, ldA::Int, n::Int, j0::Int, j1::Int
) where {T}
    @inbounds for i0 in 0:64:(n - 1)
        i1 = min(n, i0 + 64)
        jc = j0
        while jc < j1
            je = min(jc + 8, j1)
            for i in i0:(i1 - 1)
                src = _fpadd(pA, i * ldA)
                for j in jc:(je - 1)
                    _fs!(pAt, i + j * ldAt, conj(_fg(src, j)))
                end
            end
            jc = je
        end
    end
    return nothing
end

function _dense_adjoint_copy_col!(
    At::AbstractMatrix{T},
    A::AbstractMatrix{T},
    m::Int,
    n::Int,
    ldA::Int,
    threads::Integer=1,
) where {T}
    ldAt = At isa AbstractLayoutMatrix ? At.ld : stride(At, 2)
    nw = if widemul(m, n) >= _COPY_PAR_MIN
        clamp(min(Int(threads), Threads.nthreads()), 1, cld(m, 8))
    else
        1
    end
    GC.@preserve A At begin
        pA = pointer(A)
        pAt = pointer(At)
        if nw <= 1
            _dense_adjoint_copy_cols!(pAt, ldAt, pA, ldA, n, 0, m)
        else
            # Worker column ranges are multiples of 8 At columns.
            nc = cld(m, 8)
            JuliaBlas3._run_parallel_workers(
                nw,
                t -> _dense_adjoint_copy_cols!(
                    pAt,
                    ldAt,
                    pA,
                    ldA,
                    n,
                    8 * ((t * nc) ÷ nw),
                    min(m, 8 * (((t + 1) * nc) ÷ nw)),
                ),
            )
        end
    end
    return nothing
end

function _dense_adjoint_copy(A::AbstractMatrix{T}, threads::Integer=1) where {T}
    m, n = size(A)
    At = _dense_factor_alloc_like(A, T, n, m)
    if !isbitstype(T)
        @inbounds for j in 1:m, i in 1:n
            At[i, j] = conj(A[j, i])
        end
        return At
    elseif A isa AbstractLayoutMatrix{T,RowMajor}
        ldA = A.ld
        ldAt = At isa AbstractLayoutMatrix ? At.ld : stride(At, 2)
        pA = pointer(A)
        pAt = pointer(At)
        GC.@preserve A At begin
            for j in 1:m
                src = _fpadd(pA, (j - 1) * ldA)
                dst = _fpadd(pAt, (j - 1) * ldAt)
                @inbounds @simd for i in 0:(n - 1)
                    unsafe_store!(dst, conj(unsafe_load(src, i + 1)), i + 1)
                end
            end
        end
        return At
    elseif A isa AbstractLayoutMatrix{T,ColMajor}
        _dense_adjoint_copy_col!(At, A, m, n, A.ld, threads)
        return At
    elseif A isa Matrix{T}
        _dense_adjoint_copy_col!(At, A, m, n, size(A, 1), threads)
        return At
    end
    @inbounds for j in 1:m, i in 1:n
        At[i, j] = conj(A[j, i])
    end
    return At
end

function _qr_factor_inplace(At::AbstractMatrix{T}; threads::Integer, ws=nothing) where {T}
    m, n = size(At)
    k = min(m, n)
    tau = zeros(T, k)
    p = collect(1:n)
    w = _dense_factor_workspace(At, T, ws, threads)
    if _is_zig_dense(At)
        # The native kernel accepts aliased input/output descriptors and skips
        # the redundant copy when the pointers match.
        info = _zig_qr_factor!(At, At, tau, p, false, w, threads)
        return QRFactor(_zig_tight_factor(At, w, threads), tau, p, m, n, false, false, info)
    else
        info = _jl_qr_blocked!(At, tau, p, threads, w)
    end
    return QRFactor(_tight_factor(At, threads), tau, p, m, n, false, false, info)
end

function lq(A::AbstractMatrix; threads::Integer=_default_threads(), ws=nothing)
    _check_factor_eltype(eltype(A), :lq)
    T = eltype(A)
    if A isa Zig.ColMajorMatrix && (T === Float64 || T === Float32)
        # Real Zig input: Aᵀ is the same memory read row-major, so libjabr's
        # QR copies it into the factor itself (on its own pool).
        m, n = size(A)
        At = _dense_factor_alloc_like(A, T, n, m)::Zig.ColMajorMatrix{T}
        Av = Zig.LayoutMatrix{T,RowMajor}(A.mem, A.offset, n, m, A.ld)
        tau = zeros(T, min(m, n))
        p = collect(1:m)
        w = _dense_factor_workspace(At, T, ws, threads)
        info = _zig_qr_factor!(At, Av, tau, p, false, w, threads)
        Fqr = QRFactor(_zig_tight_factor(At, w, threads), tau, p, n, m, false, false, info)
        return LQFactor(Fqr, m, n)
    end
    At = _dense_adjoint_copy(A, threads)
    Fqr = _qr_factor_inplace(At; threads=threads, ws=ws)
    return LQFactor(Fqr, size(A, 1), size(A, 2))
end

function lq!(A::AbstractMatrix; kwargs...)
    F = lq(A; kwargs...)::LQFactor
    m, n = size(A)
    L = _lq_L_matrix(F)
    T = eltype(A)
    @inbounds for j in 1:n, i in 1:m
        A[i, j] = (i <= size(L, 1) && j <= size(L, 2) && i >= j) ? L[i, j] : zero(T)
    end
    return F
end

"""
    Jabr.factorize(A; kwargs...) -> LUFactor

Factor a dense matrix for solving; currently `Jabr.lu(A; kwargs...)`.
"""
factorize(A::AbstractMatrix; kwargs...) = lu(A; kwargs...)

# Dense matrix backslash: triangular views stay on the TRSM fast path,
# symmetric/Hermitian views use pivoted LDLT, and general dense matrices use LU.
function _dense_solve(A::AbstractMatrix, B::AbstractVecOrMat)
    _check_zig_args(A, B)  # before any promotion
    k = _kind(A)
    if k === :tri || k === :ptri
        return _tri_solve(A, B)
    end
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("dense solve requires a square matrix, got $(size(A))"))
    size(A, 1) == size(B, 1) ||
        throw(DimensionMismatch("A has size $(size(A)), B has size $(size(B))"))
    T0 = promote_type(eltype(A), eltype(B))
    # Solve in the division type (Int -> Float64, Rational stays Rational),
    # like LinearAlgebra's lu, so integer matrices do not hit InexactError.
    T = _solve_type(T0)
    if eltype(A) !== T || eltype(B) !== T
        if eltype(A) !== T && k === :sym
            # Converting the wrapper would give a plain matrix, which ldlt
            # reads as Hermitian; keep symmetric vs Hermitian explicit.
            P, upper, herm = _sym_source(A, :U)
            Pc = _with_eltype(T, P)
            ul = upper ? :U : :L
            A = herm ? hermitian(Pc, ul) : symmetric(Pc, ul)
        else
            A = eltype(A) === T ? A : _with_eltype(T, A)
        end
        B = if eltype(B) === T
            B
        elseif B isa AbstractVector
            copyto!(similar(B, T, (length(B),)), B)   # in B's family
        else
            _with_eltype(T, B)
        end
    end
    F = k === :sym ? ldlt(A; pivot=true) : lu(A)
    return F \ B
end

"""
    Jabr.issuccess(F::AbstractDenseFactorization) -> Bool

Whether the factorization succeeded (`F.info == 0`; with `check=false` the
first bad pivot is recorded in `info`).
"""
function issuccess(F::AbstractDenseFactorization)
    return getfield(F, :info) == 0
end
issuccess(F::LQFactor) = issuccess(F.qr)

"""
    Jabr.solve!(x, F, b; kwargs...) -> x
    Jabr.solve!(F, b; kwargs...) -> b

Solve `F * x = b` using a dense factorization, writing the result to `x`
(output-first) or overwriting `b` in place. Equivalent to
`Jabr.ldiv!(x, F, b)` / `Jabr.ldiv!(F, b)`; accepts `threads` and `ws`.
"""
function solve!(
    x::AbstractVecOrMat, F::AbstractDenseFactorization, b::AbstractVecOrMat; kwargs...
)
    return ldiv!(x, F, b; kwargs...)
end
function solve!(F::AbstractDenseFactorization, b::AbstractVecOrMat; kwargs...)
    return ldiv!(F, b; kwargs...)
end
