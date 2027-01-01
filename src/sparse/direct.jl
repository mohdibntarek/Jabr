# Sparse direct factorization solver core.
const _ZIG_CHOLESKY = Ref{Any}(nothing)
include("matrix.jl")
include("cache.jl")
include("threading.jl")
include("parallel.jl")
include("blas.jl")
include("dense.jl")
include("dense_native.jl")
include("symbolic/elimination_tree.jl")
include("symbolic/fill.jl")
include("common/types.jl")
include("common/solve.jl")
include("cholesky/simplicial.jl")
include("cholesky/dense.jl")
include("cholesky/ngpeyton.jl")
include("cholesky/baspacho.jl")
include("cholesky/mtl5.jl")
include("cholesky/blocked.jl")
include("ldlt/simplicial.jl")
include("ldlt/ngpeyton.jl")
include("ldlt/baspacho.jl")
include("ldlt/mtl5.jl")
include("ldlt/bunch_kaufman.jl")
include("ldlt/pivoted_mf.jl")
include("lu/gilbert_peierls.jl")
include("lu/dense.jl")
include("lu/right_looking.jl")
include("lu/multifrontal.jl")
include("lu/supernodal.jl")
include("lu/supernodal_compressed.jl")
include("lu/btf.jl")
include("qr/householder.jl")
include("qr/qoperator.jl")
include("qr/simplicial.jl")
include("qr/dense.jl")
include("qr/multifrontal.jl")
include("qr/supernodal.jl")
include("qr/rank_revealing.jl")
include("qr/lq.jl")
include("qr/wide.jl")
include("ordering/amd.jl")
include("ordering/amd_faithful.jl")
include("ordering/geo_nd.jl")
include("ordering/colamd.jl")
include("ordering/nested_dissection.jl")
include("ordering.jl")
include("symbolic/pattern_cache.jl")
include("autodetect.jl")
include("rank.jl")
include("utils.jl")
include("inplace.jl")

# ---------------------------------------------------------------------------
# Input normalization
# ---------------------------------------------------------------------------

# Input validation of every sparse factorization entry point, at factor time:
# - integer/rational (real or complex) element types are rejected: the
#   factors are computed in the input's type, so they would fail
#   mid-factorization (`InexactError`/`OverflowError`). They are not silently
#   promoted (unlike `LinearAlgebra`); convert with `float.(A)`. Other
#   (floating-point or custom) scalars are accepted;
# - non-finite entries are rejected: an `Inf`/`NaN` would otherwise propagate
#   into a factor reported as successful (and a `NaN` pivot defeats the pivot
#   tests). O(nnz); the same `ArgumentError` as `LinearAlgebra`'s `chkfinite`.
function _check_entries(A::SparseMatrixCSC)
    _check_float_eltype(eltype(A))
    all(isfinite, A.nzval) || _throw_nonfinite()
    return nothing
end
function _check_entries(A::AbstractMatrix)
    _check_float_eltype(eltype(A))
    all(isfinite, A) || _throw_nonfinite()
    return nothing
end
function _check_entries(
    A::Union{SymmetricView{<:Any,<:SparseMatrixCSC},HermitianView{<:Any,<:SparseMatrixCSC}}
)
    _check_float_eltype(eltype(A))
    P = parent(A)
    P.dense && return _check_entries(_full_sparse(A))
    cp = P.colptr
    rv = P.rowval
    nz = P.nzval
    # Only the referenced triangle belongs to the matrix.
    @inbounds for j in 1:(P.n), p in cp[j]:(cp[j + 1] - 1)
        i = rv[p]
        (A.upper ? i <= j : i >= j) || continue
        isfinite(nz[p]) || _throw_nonfinite()
    end
    return nothing
end
@noinline _throw_nonfinite() = throw(ArgumentError("matrix contains Infs or NaNs"))
# A finite input whose factorization overflows (or divides by a subnormal
# pivot) produces non-finite factor entries.
@noinline function _throw_nonfinite_factor()
    throw(
        OverflowError(
            "the factorization produced non-finite values (overflow or a subnormal " *
            "pivot); rescale the matrix",
        ),
    )
end
const _ExactScalar = Union{Integer,Rational,Complex{<:Integer},Complex{<:Rational}}
_check_float_eltype(::Type) = nothing
@noinline function _check_float_eltype(::Type{T}) where {T<:_ExactScalar}
    throw(
        ArgumentError(
            "sparse factorizations need a floating-point element type; got $T " *
            "(convert the matrix with `float.(A)`)",
        ),
    )
end

# A plain matrix given to `cholesky`/`ldlt` must be Hermitian (real
# symmetric); one stored triangle (or an unsymmetric matrix) throws instead of
# being silently mirrored. The symmetric/Hermitian views select one triangle.
@noinline function _throw_not_hermitian(S::SparseMatrixCSC)
    tri = if istril(S)
        "lower"
    elseif istriu(S)
        "upper"
    else
        ""
    end
    what = isempty(tri) ? "is not Hermitian (symmetric)" : "stores only its $tri triangle"
    uplo = tri == "upper" ? ":U" : ":L"
    throw(
        ArgumentError(
            "matrix $what; cholesky/ldlt need the full Hermitian matrix, or wrap it with " *
            "`hermitian(A, $uplo)`/`symmetric(A, $uplo)` to use one triangle",
        ),
    )
end

function _normalize(A::AbstractMatrix)
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("matrix must be square"))
    S = A isa SparseMatrixCSC ? A : SparseMatrixCSC(A)
    if S.dense
        S = SparseMatrixCSC(Matrix(S))
    end
    _check_entries(S)
    _check_real_diagonal(S)
    _is_hermitian_full(S) && return S
    # Hermitian by value but not by pattern (explicitly stored zeros without
    # their mirror): complete the pattern. O(nnz).
    ishermitian(S) || _throw_not_hermitian(S)
    return _symmetricize(S)
end

# A Hermitian matrix has a real diagonal; the mirroring below would silently
# drop an imaginary part (a `hermitian(A)` view ignores it, as `LinearAlgebra`).
function _check_real_diagonal(S::SparseMatrixCSC{<:Complex})
    cp = S.colptr
    rv = S.rowval
    nzv = S.nzval
    @inbounds for j in 1:(S.n), p in cp[j]:(cp[j + 1] - 1)
        rv[p] == j &&
            !iszero(imag(nzv[p])) &&
            throw(
                ArgumentError(
                    "matrix is not Hermitian: diagonal entry ($j, $j) = $(nzv[p]) is not " *
                    "real; wrap it with `hermitian(A, :L)` to use only its real part",
                ),
            )
    end
    return nothing
end
_check_real_diagonal(::SparseMatrixCSC) = nothing

# `_symmetricize` mirrors with conjugation, so a complex symmetric
# (non-Hermitian) source would silently be factored as a Hermitian matrix.
function _normalize_sym_check(::Type{T}, herm::Bool) where {T}
    herm ||
        T <: Real ||
        throw(
            ArgumentError(
                "sparse factorizations of complex symmetric (non-Hermitian) views are not supported; use `hermitian`",
            ),
        )
    return nothing
end

function _normalize_sym(A, upper::Bool, herm::Bool)
    n = size(A, 1)
    n == size(A, 2) || throw(DimensionMismatch("matrix must be square"))
    S = A isa SparseMatrixCSC ? A : SparseMatrixCSC(A)
    S.dense && (S = SparseMatrixCSC(Matrix(S)))
    _normalize_sym_check(eltype(S), herm)
    # Normalize to a lower-triangle source before mirroring: the lower triangle
    # of a Hermitian matrix stored in its upper triangle is `conj(transpose(U))`;
    # a lower-triangle source is used as is.
    if upper
        S = transpose(S)
        if herm
            S = SparseMatrixCSC(S.m, S.n, S.colptr, S.rowval, conj.(S.nzval))
        end
    end
    # Only the selected triangle is referenced by the view: drop the other one
    # (otherwise an other-triangle-only parent would be mirrored by
    # `_symmetricize`), unless the storage is already the full Hermitian matrix.
    _is_hermitian_full(S) || (S = _tril(S, 0))
    _check_entries(S)
    R = _symmetricize(S)
    return herm ? _real_diagonal(R) : R
end

# A Hermitian view references only the real part of its diagonal (as
# `Matrix(hermitian(A))` and `LinearAlgebra.Hermitian`): every backend must
# see that matrix, not the stored imaginary parts. Copies (never mutates the
# caller's parent) only when an imaginary part is present.
_real_diagonal(S::SparseMatrixCSC) = S
function _real_diagonal(S::SparseMatrixCSC{<:Complex})
    cp = S.colptr
    rv = S.rowval
    nzv = S.nzval
    found = false
    @inbounds for j in 1:(S.n), p in cp[j]:(cp[j + 1] - 1)
        found |= rv[p] == j && !iszero(imag(nzv[p]))
    end
    found || return S
    nz = copy(nzv)
    @inbounds for j in 1:(S.n), p in cp[j]:(cp[j + 1] - 1)
        rv[p] == j && (nz[p] = real(nzv[p]))
    end
    return SparseMatrixCSC(S.m, S.n, cp, rv, nz)
end
_normalize(A::SymmetricView) = _normalize_sym(parent(A), A.upper, false)
_normalize(A::HermitianView) = _normalize_sym(parent(A), A.upper, true)

# Cheap check that `S` already stores the complete Hermitian matrix (both
# triangles, conjugate values). Symmetric/Hermitian-type solve paths commonly
# construct a full symmetric matrix, so avoiding the rebuild saves an O(nnz)
# copy and allocation. Falls back on the first missing/mismatched mirror.
function _is_hermitian_full(S::SparseMatrixCSC)
    S.dense && return false
    tag = (:herm_full, eltype(S))
    nz = S.nzval
    hit = _cache_get(_HERM_FULL_CACHE, S, tag)
    if hit !== nothing
        rec = hit::Tuple{Bool,Vector}
        _cache_vec_equal(rec[2]::Vector{eltype(nz)}, nz) && return rec[1]
    end
    val = _is_hermitian_full_uncached(S)
    _cache_put!(_HERM_FULL_CACHE, S, tag, (val, copy(nz)))
    return val
end

function _is_hermitian_full_uncached(S::SparseMatrixCSC)
    n = S.n
    cp = S.colptr
    rv = S.rowval
    nzv = S.nzval
    lower = 0
    diag = 0
    @inbounds for j in 1:n
        for p in cp[j]:(cp[j + 1] - 1)
            i = rv[p]
            i == j && (diag += 1; continue)
            i < j && continue
            lower += 1
            lo = cp[i]
            hi = cp[i + 1] - 1
            found = 0
            while lo <= hi
                mid = (lo + hi) >>> 1
                ri = rv[mid]
                if ri == j
                    found = mid
                    break
                elseif ri < j
                    lo = mid + 1
                else
                    hi = mid - 1
                end
            end
            found == 0 && return false
            nzv[found] == conj(nzv[p]) || return false
        end
    end
    return 2 * lower + diag == length(nzv)
end

# Mirror an upper-triangle-only Hermitian matrix into the full storage.
function _symmetricize_upper(S::SparseMatrixCSC)
    n = S.n
    cp = S.colptr
    rv = S.rowval
    nzv = S.nzval
    T = eltype(S)
    down = zeros(Int, n)
    @inbounds for r in 1:n
        for p in cp[r]:(cp[r + 1] - 1)
            i = rv[p]
            i < r && (down[i] += 1)
        end
    end
    fcp = zeros(Int, n + 1)
    fcp[1] = 1
    @inbounds for c in 1:n
        upper = 0
        hasdiag = false
        for p in cp[c]:(cp[c + 1] - 1)
            i = rv[p]
            i < c && (upper += 1)
            i == c && (hasdiag = true)
        end
        fcp[c + 1] = fcp[c] + upper + (hasdiag ? 1 : 0) + down[c]
    end
    k = fcp[n + 1] - 1
    frow = Vector{Int}(undef, k)
    fval = Vector{T}(undef, k)
    fp = copy(fcp)
    @inbounds for c in 1:n
        pos = fcp[c]
        for p in cp[c]:(cp[c + 1] - 1)
            i = rv[p]
            i <= c || continue
            frow[pos] = i
            fval[pos] = nzv[p]
            pos += 1
        end
        fp[c] = pos
    end
    @inbounds for r in 1:n
        for p in cp[r]:(cp[r + 1] - 1)
            i = rv[p]
            i < r || continue
            idx = fp[i]
            frow[idx] = r
            fval[idx] = conj(nzv[p])
            fp[i] += 1
        end
    end
    return _csc_sort_rows!(n, n, fcp, frow, fval)
end

# Build a full symmetric (Hermitian for complex) matrix from the stored lower
# triangle. Direct O(nnz) CSC construction (no COO round-trip, no per-column
# sort): column c of the result is the mirrored rows (ascending), the diagonal,
# and the stored lower entries (already ascending). If the input already stores
# the full Hermitian matrix it is returned as is (a non-Hermitian full matrix
# throws); an upper-triangle-only input is also supported and mirrored.
function _symmetricize(S::SparseMatrixCSC)
    S.dense && return _symmetricize(SparseMatrixCSC(Matrix(S)))
    _is_hermitian_full(S) && return S
    n = S.n
    colptr = S.colptr
    rowval = S.rowval
    nzval = S.nzval
    T = eltype(S)

    has_lower = false
    has_upper = false
    updeg = fill!(Vector{Int}(undef, n), zero(Int))
    @inbounds for r in 1:n
        for p in colptr[r]:(colptr[r + 1] - 1)
            i = rowval[p]
            if i > r
                has_lower = true
                updeg[i] += 1
            elseif i < r
                has_upper = true
            end
        end
    end
    if !has_lower && has_upper
        return _symmetricize_upper(S)
    end
    # Both triangles stored: only one is read below, so a non-Hermitian matrix
    # would silently be replaced by the Hermitian matrix of its lower triangle.
    has_lower &&
        has_upper &&
        !ishermitian(S) &&
        throw(
            ArgumentError(
                "matrix is not Hermitian (symmetric); pass only one triangle or wrap it with `hermitian(A, :L)`/`symmetric(A, :L)` to select the triangle to use",
            ),
        )

    # Column pointers: column c = updeg[c] mirrors ++ [diagonal] ++ lower entries.
    fcp = fill!(Vector{Int}(undef, n + 1), zero(Int))
    fcp[1] = 1
    @inbounds for c in 1:n
        lo = 0
        hasdiag = false
        for p in colptr[c]:(colptr[c + 1] - 1)
            i = rowval[p]
            i > c && (lo += 1)
            i == c && (hasdiag = true)
        end
        fcp[c + 1] = fcp[c] + updeg[c] + (hasdiag ? 1 : 0) + lo
    end

    k = fcp[n + 1] - 1
    frow = fill!(Vector{Int}(undef, k), zero(Int))
    fval = fill!(Vector{T}(undef, k), zero(T))

    # Fill mirrors: for each lower entry (i, r) (i > r), place the mirror (r, i)
    # into column i at row r. Iterating r ascending keeps each column sorted.
    fp = copy(fcp)
    @inbounds for r in 1:n
        for p in colptr[r]:(colptr[r + 1] - 1)
            i = rowval[p]
            i > r || continue
            idx = fp[i]
            frow[idx] = r
            fval[idx] = conj(nzval[p])
            fp[i] += 1
        end
    end

    # Fill diagonal + stored lower entries (already ascending, rows >= c).
    @inbounds for c in 1:n
        pos = fcp[c] + updeg[c]
        for p in colptr[c]:(colptr[c + 1] - 1)
            i = rowval[p]
            i < c && continue
            frow[pos] = i
            fval[pos] = nzval[p]
            pos += 1
        end
    end

    return _csc_sort_rows!(n, n, fcp, frow, fval)
end

# Every `shift` keyword (sparse, dense-backed and `method = :dense` paths
# alike) must be a finite nonnegative real.
function _check_shift(ε::Real)
    (isfinite(ε) && ε >= 0) ||
        throw(ArgumentError("shift must be finite and nonnegative; got $ε"))
    return nothing
end

# Return a copy of `S` with `ε` added to every diagonal entry (inserting a
# diagonal entry where one is structurally absent). Used to factor the
# regularized matrix `A + ε*I` without materializing `I`.
# The shift is a parameter, not data: it is converted to the matrix's real
# type (a `Float64` shift keeps a `Float32` matrix `Float32`, as the dense
# paths do) instead of promoting the factorization.
function _shift_diag(S::SparseMatrixCSC, ε::Real)
    _check_shift(ε)
    iszero(ε) && return S
    S.dense && return _shift_diag(SparseMatrixCSC(Matrix(S)), ε)
    n = S.n
    Tv = eltype(S)
    e = convert(real(Tv), ε)
    # Direct CSC copy that updates existing diagonal slots and inserts missing
    # ones in O(nnz + n) without a COO round-trip/sort.
    cp = S.colptr
    rv = S.rowval
    nzv = S.nzval
    outcp = Vector{Int}(undef, n + 1)
    outcp[1] = 1
    @inbounds for j in 1:n
        hasdiag = false
        for p in cp[j]:(cp[j + 1] - 1)
            rv[p] == j && (hasdiag=true; break)
        end
        outcp[j + 1] = outcp[j] + (cp[j + 1] - cp[j]) + (hasdiag ? 0 : 1)
    end
    nnzout = outcp[n + 1] - 1
    orow = Vector{Int}(undef, nnzout)
    oval = Vector{Tv}(undef, nnzout)
    @inbounds for j in 1:n
        pos = outcp[j]
        inserted = false
        for p in cp[j]:(cp[j + 1] - 1)
            r = rv[p]
            if !inserted && r > j
                orow[pos] = j
                oval[pos] = Tv(e)
                pos += 1
                inserted = true
            end
            orow[pos] = r
            if r == j
                oval[pos] = Tv(nzv[p]) + Tv(e)
                inserted = true
            else
                oval[pos] = Tv(nzv[p])
            end
            pos += 1
        end
        if !inserted
            orow[pos] = j
            oval[pos] = Tv(e)
        end
    end
    return _csc_sort_rows!(n, n, outcp, orow, oval)
end

# Cheap subset check for an analysis/factorization reuse: every stored lower
# (or diagonal) entry of the new permuted matrix must be present in the symbolic
# factor pattern; otherwise extra entries would be ignored by the symbolic-driven
# numeric kernels.
function _validate_analysis_pattern(sym::SymbolicFactor, Ap::SparseMatrixCSC)
    n = sym.n
    cp = Ap.colptr
    rv = Ap.rowval
    Lp = sym.Lp
    Li = sym.Li
    @inbounds for j in 1:n
        q = Lp[j]
        qend = Lp[j + 1] - 1
        for p in cp[j]:(cp[j + 1] - 1)
            r = rv[p]
            r < j && continue
            while q <= qend && Li[q] < r
                q += 1
            end
            (q <= qend && Li[q] == r) || throw(
                ArgumentError(
                    "analysis symbolic pattern does not cover new entry ($r, $j); " *
                    "re-analyze after changing the sparsity pattern",
                ),
            )
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Method dispatch
# ---------------------------------------------------------------------------

# Backends with a genuinely threaded code path (level-parallel supernodes,
# threaded pivoted-front updates or chunked dense kernels); an explicit
# `parallel = true` with any other method throws (see `_check_parallel_method`).
const _CHOL_PARALLEL = (:ngpeyton, :baspacho, :mtl5)
const _LDLT_PARALLEL = (:ngpeyton, :baspacho, :mtl5, :bunch_kaufman_supernodal)

const METHOD_ALIASES = Dict{Symbol,Symbol}(
    :supernodal => :ngpeyton,
    :left => :ngpeyton,
    :left_looking => :ngpeyton,
    :multifrontal => :baspacho,
    :block => :baspacho,
    :right => :mtl5,
    :right_looking => :mtl5,
    :bk => :bunch_kaufman,
    :pivoted => :bunch_kaufman_supernodal,
    :bunch_kaufman_mf => :bunch_kaufman_supernodal,
    :bk_supernodal => :bunch_kaufman_supernodal,
)

function _canonical_method(m::Symbol)
    m == :auto && return :auto
    return get(METHOD_ALIASES, m, m)
end

function _cholesky_method(
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    method::Symbol,
    enabled::Bool,
    check::Bool,
    tol::Real=0.0,
    blas::Symbol=:auto;
    dense_input::Bool=false,
)
    if method == :auto
        method = _auto_method(sym, enabled, dense_input)
    end
    if method == :simplicial
        return simplicial_cholesky(Ap, sym, p, check, tol)
    elseif method == :dense
        return dense_cholesky(Ap, p, check, blas) # COV_EXCL_LINE
    elseif method == :ngpeyton
        return ngpeyton_cholesky(Ap, sym, p, enabled, check, blas)
    elseif method == :baspacho
        return baspacho_cholesky(Ap, sym, p, enabled, check, blas)
    elseif method == :mtl5
        return mtl5_cholesky(Ap, sym, p, check, blas; enabled=enabled)
    elseif method == :blocked
        throw( # COV_EXCL_LINE
            ArgumentError(
                ":blocked must be used through cholesky() (it performs its own block detection/ordering)",
            ),
        )
    else
        throw(ArgumentError("unknown Cholesky method :$method"))
    end
end

# ---------------------------------------------------------------------------
# Automatic method selection (benchmark-informed; see benchmark/CHARACTERIZATION.md)
# ---------------------------------------------------------------------------
#
# `:auto` is resolved in two stages (see `cholesky`): first a block-structure
# check — if the matrix has dense b×b blocks (b DOFs per node) *and* wide
# block supernodes (3D-like fill, e.g. 3D elasticity), the FEM-aware `:blocked`
# backend is used. Otherwise the scalar heuristic below (`_auto_method`) picks
# between the scalar backends.
#
# The benchmark (benchmark/results/bench_*.csv plus a dedicated dense/arrowhead
# sweep) shows the crossover is structural: the supernodal backends only win
# when a single *dense* block dominates the factor — i.e. the widest supernode
# spans a sizable fraction of n. On 2D/3D grids and banded matrices `:simplicial`
# is fastest because the supernodal gather/scatter + dense-block allocation never
# amortizes against BLAS-3; on a dense leading block or a fully-dense matrix the
# supernodal BLAS-3 kernels win.
#
# On dense factors the supernodal backends are all within ~2× of each other and
# 3–10× faster than `:simplicial`; the right-looking `:mtl5` is the pick because
# it is the *only* backend that also wins on the moderately-filled 3D-grid case
# (wide-but-sparse supernodes), while remaining tied with `:ngpeyton`/`:baspacho`
# on fully-dense matrices. `:simplicial` is also always used for tiny matrices
# where overhead dominates. Supernode width relative to n (not raw fill fraction,
# which is inflated on small matrices by boundary effects) is the signal.
#
# Known limitation: a large 3D Laplacian (grid3d n=8000) has supernodes of width
# ≈ 0.08n — below the n/8 dense-block threshold — so `:auto` still picks
# `:simplicial` there even though `:mtl5` is ~1.6× faster. That case is not
# distinguished from dense-block structure by width alone.
# Fill density of the supernodal diagonal blocks: actual nonzeros in the
# amalgamated supernodes' lower-triangular blocks over their dense triangular
# size. ≈ 1.0 for genuinely dense blocks (FEM block-diagonal), ≈ 0.6–0.8 for
# relaxed 3D-grid supernodes, ≈ 0.3 for a relaxed band (which stays band-sparse).
function _supernodal_fill(sym::SymbolicFactor)
    w = sym.super_last .- sym.super_first .+ 1
    dense = sum(ww * (ww + 1) ÷ 2 for ww in w)
    dense == 0 && return 0.0
    Lp, Li = sym.Lp, sym.Li
    actual = 0
    @inbounds for s in eachindex(sym.super_first)
        f = sym.super_first[s]
        l = sym.super_last[s]
        for j in f:l
            for q in Lp[j]:(Lp[j + 1] - 1)
                i = Li[q]
                (j <= i <= l) && (actual += 1)
            end
        end
    end
    return actual / dense
end

function _auto_method(sym::SymbolicFactor, enabled::Bool, dense_input::Bool=false)
    n = sym.n
    n <= 64 && return :simplicial
    # A ~fully dense factor (≥80% of the full lower triangle): LAPACK's blocked
    # dense Cholesky (potrf) beats every sparse backend, whose assembly/scatter
    # never amortizes against BLAS-3 on a dense factor. This is only allowed for
    # a *dense* operand (a dense `AbstractMatrix` or the dense-backed
    # `SparseMatrixCSC`) — a sparse-backed operand must keep a sparse backend
    # (the sparse-first contract; `:auto` never densifies).
    dense_input && sum(sym.colcount) >= 0.8 * (n * (n + 1) / 2) && return :dense
    w = sym.super_last .- sym.super_first .+ 1
    maxsup = maximum(w)
    # A supernode amortizes the supernodal BLAS-3 kernels when it is wide enough
    # in absolute terms (≥256 columns) *or* spans ≥n/8 (≥64 columns), and its
    # diagonal block is dense enough. 3D-grid factors have maxsup ≈ 0.08n (below
    # n/8) but ~60–80% block fill, so they need the absolute-width branch; a
    # relaxed *band* (~30% fill) stays band-sparse and remains on `:simplicial`.
    if maxsup >= 256 || (maxsup * 8 >= n && maxsup >= 64)
        fill = _supernodal_fill(sym)
        # genuinely dense blocks (≈100% fill, e.g. FEM block-diagonal): the
        # left-looking `:ngpeyton` wins. Relaxed 3D-grid blocks (~60–80% fill):
        # the right-looking `:mtl5` (or threaded `:baspacho`) wins.
        fill >= 0.9 && begin
            fill_total = sum(sym.colcount) / (n * (n + 1) / 2)
            return fill_total >= 0.5 ? :ngpeyton : (enabled ? :baspacho : :mtl5)
        end
        (fill >= 0.6 || (maxsup * 8 >= n && fill >= 0.5)) &&
            return (enabled ? :baspacho : :mtl5)
    end
    return :simplicial
end

# LDLᵀ method selection. The supernodal LDLᵀ backends now amortize BLAS-3 (the
# weighted rank-k Schur complement `A·D·Aᴴ` and the descendant updates are gemms
# — see `dense.jl`/`ngpeyton.jl`), so they beat `:simplicial` on dense factors
# (~4–7×) and on wide dense-supernode factors (3D grids, ~3×), while `:simplicial`
# stays fastest on narrow/banded factors. `:auto` routes to a supernodal backend
# when the factor is ~dense or a supernode is wide enough (≥256 columns) and
# reasonably dense (≥50% fill) for the BLAS-3 kernels to amortize; otherwise it
# keeps `:simplicial`. `:bunch_kaufman` remains opt-in for 2×2 pivoting.
function _auto_ldlt_method(sym::SymbolicFactor, enabled::Bool)
    n = sym.n
    n <= 64 && return :simplicial
    fill = sum(sym.colcount) / (n * (n + 1) / 2)
    w = sym.super_last .- sym.super_first .+ 1
    maxsup = maximum(w)
    if fill >= 0.5
        return enabled ? :baspacho : :mtl5 # COV_EXCL_LINE
    end
    # Wide, dense supernodes with low total factor fill (scalar 3-D grids and
    # regularized saddle-point systems) are dominated by the serial right-looking
    # mtl5 kernel; threaded baspacho overhead is not amortized here.
    if maxsup >= 128 && _supernodal_fill(sym) >= 0.5
        return :mtl5
    end
    return :simplicial
end

# LU method selection: benchmarked crossovers are structural, not width-based.
# On sparse/structured/banded matrices the left-looking `:gilbert_peierls` wins
# (1.5–3× faster than `:klu` on 2D grids and banded matrices), whereas on
# dense/random matrices the frontal `:multifrontal` wins (1.8–2× faster than
# `:supernodal` and ~9× faster than `:gilbert_peierls`). The distinguishing
# feature is the *initial density*: grids/banded matrices are ≲0.5% dense and
# take `:gilbert_peierls`, while matrices dense enough (≥ n²/8) for the frontal
# BLAS-3 kernels to amortize take `:multifrontal`. (The supernode-width signal
# used by Cholesky's `_auto_method` does *not* transfer — a banded etree still
# has one long chain whose amalgamated supernodes are wide but sparse, so width
# over-predicts BLAS-3 payoff.)
function _all_diag_positive(S::SparseMatrixCSC)
    n = S.n
    cp = S.colptr
    rv = S.rowval
    nz = S.nzval
    @inbounds for j in 1:n
        found = false
        for p in cp[j]:(cp[j + 1] - 1)
            r = rv[p]
            r == j && begin
                nz[p] > 0 || return false
                found = true
                break
            end
            r > j && break
        end
        found || return false
    end
    return true
end

function _auto_lu_method(
    S::SparseMatrixCSC, fill::Float64, enabled::Bool, dense_input::Bool=false
)
    n = S.n
    n <= 64 && return :gilbert_peierls
    # A dense operand (dense `AbstractMatrix` or dense-backed `SparseMatrixCSC`)
    # may use the LAPACK dense backend. A sparse-backed operand must not: `:auto`
    # never densifies (sparse-first contract), so a genuinely dense *pattern*
    # still routes to the sparse `:multifrontal` backend.
    if dense_input
        nnz(S) >= (n * n) ÷ 2 && return :dense
        fill >= _dense_fill_threshold(n) && return :dense
    end
    # Sparse-backed dense patterns: serial supernodal is measured faster than
    # multifrontal (and never densifies); under threading keep the parallel
    # multifrontal/supernodal policy below.
    if !enabled && n >= 64 && nnz(S) * 2 >= n * n
        return :supernodal
    end
    # Dense-pattern or high-fill irregular/random problems benefit strongly
    # from the BLAS-3 frontal kernels, while low-fill grids/bands stay on the
    # sparse left-looking Gilbert-Peierls kernel. For large high-fill matrices
    # under threading, the left-looking supernodal gather beats the threaded
    # multifrontal scheduler on irregular patterns.
    if nnz(S) * 8 >= n * n || fill >= _dense_fill_threshold(n)
        enabled && n >= 1000 && return :supernodal
        return :multifrontal
    end
    return :gilbert_peierls
end

# Crossover for the dense (LAPACK) LU backend: getrf does ~2/3·n³ BLAS-3 flops and
# beats the sparse backends once the factor fill exceeds ~1.4/√n of n² (empirical
# fit over n ∈ {500,1000,2000}; the crossover fill ratio shrinks with n because
# the sparse backends' per-nnz scatter is far more expensive than a BLAS-3 flop).
_dense_fill_threshold(n::Integer) = 1.4 / sqrt(n)

# QR method selection: `:simplicial` wins on every benchmarked sparse case, but
# a dense operand makes `R` fill ~completely, where the sparse backends trail
# SPQR (dense Householder BLAS-3) by ~20×. So `:auto` selects `:dense` (dense
# Householder QR) only for a dense operand (dense `AbstractMatrix` or
# dense-backed `SparseMatrixCSC`) and `:simplicial` otherwise; a sparse-backed
# operand never densifies under `:auto`.
function _auto_qr_method(C::SparseMatrixCSC, enabled::Bool, dense_input::Bool=false)
    if dense_input && eltype(C) <: BlasFloat && nnz(C) >= (C.m * C.n) ÷ 2
        return :dense
    end
    # Large sparse BlasFloat patterns (e.g. 2-D/3-D FEM/grids, random graphs)
    # have enough supernodal fronts for the compact-WY/BLAS-3 backend to pay
    # off; narrow low-fill patterns (bands, small/medium matrices) stay
    # simplicial. A 5-point 2-D grid has nnz/n ≈ 4.9, so threshold 4·n catches
    # grids while leaving banded/tridiagonal patterns on simplicial.
    if eltype(C) <: BlasFloat && C.n >= 128 && nnz(C) >= 4 * C.n
        return :supernodal
    end
    # Dense square patterns (e.g. dense indefinite/sparse-backed full CSC)
    # benefit from the compact-WY supernodal fronts from a slightly smaller
    # size; rectangular and low-fill patterns remain simplicial.
    if eltype(C) <: BlasFloat && C.m == C.n && C.n >= 96 && nnz(C) * 2 >= C.m * C.n
        return :supernodal
    end
    return :simplicial
end

# ---------------------------------------------------------------------------
# Learned method selection (features + GBDT inference)
# ---------------------------------------------------------------------------

include("selector/features.jl")
include("selector/selector.jl")

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

struct CholeskyAnalysis
    sym::SymbolicFactor
    p::Vector{Int}
    ip::Vector{Int}
    relax::Bool
    relax_fill::Float64
    supernode_min::Int
end

perm(an::CholeskyAnalysis) = an.p
colperm(an::CholeskyAnalysis) = an.p

"""
    cholesky(A; check = true, method = :auto, ordering = :auto, perm = nothing, parallel = :auto, tol = 0.0, shift = 0.0)

Sparse Cholesky factorization of the symmetric positive-definite matrix `A`.
`A` must be Hermitian (real symmetric) by value: a plain matrix storing one
triangle or an unsymmetric matrix throws `ArgumentError` (use
`hermitian(A, uplo)`/`symmetric(A, uplo)` to factor from one triangle), as do
`Inf`/`NaN` entries and integer/rational element types (convert with
`float.(A)`). The factor satisfies `A[perm(F), perm(F)] ≈ L * L'`;
`Jabr.perm(F)` returns the 1-based permutation `p[new] = old` actually used.

# Custom ordering
- `perm = p` — explicit 1-based Julia permutation of length `n` with
  `p[new] = old` (row/column `p[new]` of `A` moves to position `new`; the
  factor is of `A[p, p]`). `p` must be a permutation of `1:n`; wrong length,
  out-of-range entries, or duplicates throw `ArgumentError`. An explicit `perm`
  always overrides `ordering` and disables automatic grid/AMD/blocked/dense
  ordering heuristics (the chosen backend must factor `A[p, p]` in this order).
- `ordering = p` — alias for `perm = p` (an integer permutation vector).
- `ordering = :user` / `:custom` / `:perm` — require `perm = p`; passing one of
  these without `perm` throws `ArgumentError`.
- Dense (`method = :dense`) and all scalar supernodal/simplicial backends honor
  an explicit permutation exactly. `method = :blocked` factors block-aligned
  supernodes: an explicit custom permutation is accepted only when it preserves
  the detected node blocks (`b` consecutive DOFs per node, increasing within a
  block); otherwise it throws an `ArgumentError` naming the offending block.
  With `method = :auto` and an explicit permutation the automatic blocked
  selection is skipped so the custom order is never replaced.

# `check`
- `true` — throw `PosDefException` if a non-positive pivot is encountered.
- `false` — return a [`FailedSparseFactor`](@ref) instead (as `LinearAlgebra`:
  `issuccess(F)` is `false`, `F.info` is the failing pivot, and solving with it
  throws the `PosDefException`).

# `tol`
- `0` (default) — exact factorization.
- `> 0` — incomplete (threshold) Cholesky on the `:simplicial` backend: drop
  off-diagonal entries of `L` with magnitude below `tol` (`A ≈ L L'`).

# `shift`
- `ε ≥ 0` — factor `A + εI` instead of `A` (diagonal regularization). This makes
  the factorization well-posed for singular or nearly singular (semidefinite)
  matrices; `0` (default) means no shift. A negative or non-finite `ε` throws
  `ArgumentError`; `ε` is converted to the matrix's (real) element type.

# `ordering`
- `:auto` (default) — the fill-reducing heuristic: the natural order for a
  banded (well-ordered) pattern; on a structurally detected regular tensor
  grid, geometric nested dissection (`:geo`) for a 2-D scalar grid (one
  unknown per node: cheaper to compute and with a better assembly tree,
  although its fill can exceed AMD's) and for a vector-valued grid when its
  fill beats AMD's by a 2% margin; AMD otherwise (3-D scalar grids and
  irregular patterns). With `method = :auto` or `:blocked`, the block-FEM
  node ordering is chosen the same way.
- `:amd` — approximate minimum degree (`amd`) on the symmetric pattern, always
  (the banded and grid shortcuts are `:auto`'s); with `method = :blocked`,
  AMD of the node graph.
- `:nd` / `:nested_dissection` — nested dissection. On a detected regular grid
  this uses the geometric variant `:geo`.
- `:geo` / `:geometric_nested_dissection` — geometric nested dissection
  (recursive coordinate bisection); requires a detected regular grid, and
  throws otherwise.
- `:natural` — natural column order.
- `perm` — an explicit permutation (overrides `ordering`).

# `method`
- `:simplicial` — simplicial left-looking.
- `:ngpeyton` (`:supernodal`, `:left`) — supernodal left-looking.
- `:baspacho` (`:multifrontal`, `:block`) — multifrontal supernodal.
- `:mtl5` (`:right`) — supernodal right-looking.
- `:dense` — dense LAPACK-style blocked Cholesky on the materialized matrix
  (dense `AbstractMatrix` / dense-backed `SparseMatrixCSC`, or an explicit
  request on a sparse matrix). Honors an explicit `perm` by packing `A[p, p]`
  before the dense factorization.
- `:blocked` — FEM-aware supernodal: detects a dense b×b block structure
  (b DOFs per node, e.g. 3D elasticity), runs AMD + symbolic on the compressed
  n/b × n/b node graph, and factors block-aligned (multiple-of-b, fully dense)
  supernodes. Falls back to `:simplicial` when no block structure is found.
  A custom `perm` must be block-aligned (see above) or an `ArgumentError` is
  thrown.
- `:auto` — benchmark-informed, thread-aware selection. For sparse SPD inputs
  with default options a small learned GBDT selector (`selector/`) reads
  scale-free matrix/symbolic-factor features and chooses among the scalar
  backends, with the analytic rules below as its fallback when the model is
  unavailable, out of distribution, or not confident. First it detects a dense
  b×b block structure (b DOFs per node); if found and the block supernodes are
  wide enough to amortize BLAS-3 (3D-like fill, e.g. 3D elasticity) it uses
  `:blocked`, otherwise it falls back to the scalar selection. The analytic
  fallback uses `:simplicial` for tiny/narrow-supernode matrices; for matrices
  with a dense block it uses the level-scheduled `:ngpeyton` when `parallel` is
  enabled and the serial right-looking `:mtl5` otherwise. `:auto` never selects
  `:dense` for a sparse-backed matrix — pass `method = :dense` (or a dense
  `Matrix`) explicitly.

# `parallel`
- `:auto` (default) — multithreading when `Threads.nthreads() > 1`, and the
  thread-aware `:auto` method selection above. Only `:ngpeyton`/`:baspacho`
  (level-parallel supernodes) and `:mtl5` (chunked dense kernels) have threaded
  code paths; the other methods run serially.
- `:none` / `false` — serial: the serial-optimal `:auto` method selection plus
  single-threaded computation (the BLAS thread count is dropped to 1 during the
  supernodal factorization, so the dense-BLAS-3 blocks do not oversubscribe).
- `true` — request the parallel path. An explicit method without a threaded
  implementation (`:simplicial`, `:blocked`, `:dense`) throws an
  `ArgumentError` instead of silently running serially. Parallel-capable
  methods still run levels/blocks below their work thresholds serially.

# `supernode_min`
- Amalgamates adjacent fundamental supernodes into blocks of at least this width
  so the dense (BLAS-3) kernels amortize (used by the right-looking `:mtl5`
  backend; the left-looking and multifrontal backends use the fundamental
  supernodes regardless). Larger values trade more zero-padding for denser
  blocks; `0` disables amalgamation.

# `blas`
- `:auto` (default) — single-threaded BLAS inside the supernodal backends (which
  provide their own `_parfor` parallelism), multi-threaded BLAS for the pure
  dense backends.
- `:single` (`:one`/`false`) — force single-threaded BLAS everywhere.
- `:multi` (`:all`/`true`) — force multi-threaded BLAS everywhere (including the
  supernodal backends, to test oversubscription).
"""
function cholesky(
    A::Union{
        SparseMatrixCSC,
        SymmetricView{<:Any,<:SparseMatrixCSC},
        HermitianView{<:Any,<:SparseMatrixCSC},
    };
    check::Bool=true,
    method::Symbol=:auto,
    ordering=:auto,
    perm=nothing,
    supernode_min::Int=16,
    parallel=:auto,
    tol::Real=0.0,
    shift::Real=0.0,
    relax::Bool=false,
    relax_fill::Real=0.3,
    blas=:auto,
    _fast::Bool=true,
)
    # `check = false` (as `LinearAlgebra`): a failure returns a
    # `FailedSparseFactor` (`issuccess(F) == false`) instead of throwing.
    # `let`: the closure must not capture variables reassigned below
    # (they would be boxed, making the function type-unstable).
    check || return let blas = blas
        _unchecked(PosDefException, size(A, 1), eltype(A)) do
            return cholesky(
                A;
                check=true,
                method=method,
                ordering=ordering,
                perm=perm,
                supernode_min=supernode_min,
                parallel=parallel,
                tol=tol,
                shift=shift,
                relax=relax,
                relax_fill=relax_fill,
                blas=blas,
                _fast=_fast,
            )
        end
    end
    A isa SymmetricView && _normalize_sym_check(eltype(A), false)
    mth = _canonical_method(method)
    blas = _resolve_blas(blas)
    tol < 0 && throw(ArgumentError("tol must be nonnegative"))
    if tol > 0
        (mth == :simplicial || mth == :auto) || throw(
            ArgumentError(
                "tol > 0 (incomplete Cholesky) is supported only by method = :simplicial; got :$mth",
            ),
        )
        mth == :auto && (mth = :simplicial)
    end
    _check_parallel_method(parallel, mth, _CHOL_PARALLEL, "Cholesky")
    _check_shift(shift)
    if _fast &&
        mth == :auto &&
        _ZIG_CHOLESKY[] !== nothing &&
        get(ENV, "JABR_ZIG_CHOLESKY", "0") in ("1", "true", "yes") &&
        check &&
        ordering === :auto &&
        perm === nothing &&
        supernode_min == 16 &&
        tol == 0 &&
        shift == 0 &&
        !relax &&
        relax_fill == 0.3 &&
        blas == :auto &&
        A isa SparseMatrixCSC &&
        !A.dense &&
        (eltype(A) === Float32 || eltype(A) === Float64) &&
        get(ENV, "JABR_PURE_FLOAT", "0") ∉ ("1", "true", "yes")
        # Zig owns the whole decision: no ordering/symbolic/feature work is
        # done on the Julia side for Float32/Float64 (beyond the O(nnz) input
        # checks of `_normalize`).
        _check_entries(A)
        _is_hermitian_full(A) || ishermitian(A) || _throw_not_hermitian(A)
        threads = _resolve_parallel(parallel) ? Threads.nthreads() : 1
        return _ZIG_CHOLESKY[](
            A; ordering=:auto, threads=threads, symmetric=true, method=:auto
        )
    end
    # Validate `ordering`/`perm` up front: the dense and blocked fast paths
    # below return before `_resolve_perm`, so an invalid keyword must be
    # rejected here to stay backend-independent (see `_validate_ordering`).
    _validate_ordering(
        ordering,
        perm,
        size(A, 1),
        (
            :natural,
            :amd,
            :auto,
            :nd,
            :nested_dissection,
            :geo,
            :geometric_nested_dissection,
        ),
        "unknown ordering :$ordering; use :natural, :amd, :auto, :nd, :geo, or pass `perm`",
    )
    explicit_perm = _has_explicit_perm(ordering, perm)
    # Dense fast-path: a ~dense input goes straight to the native blocked
    # Cholesky (potrf), skipping the sparse conversion/symmetrization/ordering/
    # symbolic entirely (all of which are O(n²) scans that dominate the O(n³)
    # factorization for a dense matrix). It is only taken for a genuinely dense
    # operand (a dense `AbstractMatrix` or the dense-backed `SparseMatrixCSC`)
    # under `:auto`, or for an explicit `method = :dense`; a sparse-backed
    # matrix must stay sparse under `:auto` (the sparse-first contract).
    # Explicit custom permutations and non-default ordering symbols skip this
    # fast path so the requested ordering is actually applied.
    dense_input = !(A isa SparseMatrixCSC) || A.dense
    if (mth == :dense || (mth == :auto && dense_input)) &&
        !explicit_perm &&
        ordering in (:amd, :auto, :natural)
        n = size(A, 1)
        size(A, 2) == n || throw(DimensionMismatch("matrix must be square"))
        M = nothing
        if A isa Matrix
            thresh = (n * n) ÷ 2
            cnt = 0
            dense_enough = thresh == 0
            @inbounds for v in A
                if !iszero(v)
                    cnt += 1
                    if cnt >= thresh
                        dense_enough = true
                        break
                    end
                end
            end
            if dense_enough
                M = Matrix(A)
            end
        elseif A isa SparseMatrixCSC
            if A.dense || nnz(A) >= (n * n) ÷ 2
                M = Matrix(A)
            end
        else
            S0 = SparseMatrixCSC(A)
            if nnz(S0) >= (n * n) ÷ 2
                M = Matrix(S0)
            end
        end
        if M !== nothing
            # As `_normalize` on the sparse path: finite entries, and a plain
            # matrix must be Hermitian (a view's `M` is by construction).
            _check_entries(M)
            A isa SparseMatrixCSC && !_dense_ishermitian(M) && _throw_not_hermitian(A)
            if shift != 0
                for i in 1:n
                    M[i, i] += shift
                end
            end
            @static if _DENSE_BACKEND_ZIG_COMPILED
                if _effective_dense_backend(eltype(M)) === :zig
                    Fz = _zig_dense_cholesky(M, check, blas)
                    Fz === nothing || return Fz
                end
            end
            # Capture a single-assignment copy (a captured `M` would be boxed).
            Md = M
            _with_blas(
                () -> _blocked_chol_lower!(Md, _NB_CHOL, check), _dense_blas_single(blas)
            )
            nzval = Vector{eltype(M)}(undef, n * (n + 1) ÷ 2)
            _dense_pack_lower!(nzval, M, n)
            L = SparseMatrixCSC{eltype(M)}(:lower, n, n, nzval)
            colcount = Vector{Int}(undef, n)
            @inbounds for j in 1:n
                colcount[j] = n - j + 1
            end
            return SimplicialFactor(L, collect(1:n), collect(1:n), colcount)
        end
    end
    S = _normalize(A)
    S = _shift_diag(S, shift)
    enabled = _resolve_parallel(parallel)
    model_parallel = enabled && Threads.nthreads() > 1
    banded = false
    # Explicit custom order overrides the automatic ordering and all backend
    # heuristics that would replace it (dense/grid/blocked/learned selection).
    _ord_norm, explicit_p = _normalize_order(ordering, perm, size(S, 1))
    explicit_perm = explicit_p !== nothing
    selector_ok =
        mth == :auto &&
        size(S, 1) > 64 &&
        !dense_input &&
        tol == 0 &&
        !explicit_perm &&
        supernode_min == 16 &&
        relax_fill == 0.3 &&
        blas == :auto &&
        _ord_norm in
        (:amd, :auto, :nd, :nested_dissection, :geo, :geometric_nested_dissection)
    scalar_grid = false
    grid_checked = false
    grid = nothing
    prefer_mtl5 = false
    auto_tag = nothing
    if mth == :blocked
        b = _grid_block_size(S)
        if b > 1
            return blocked_cholesky(
                S,
                b;
                check=check,
                enabled=enabled,
                blas=blas,
                perm=explicit_p,
                ordering=_ord_norm,
            )
        end
        mth = :simplicial # COV_EXCL_LINE
    elseif mth == :auto && !explicit_perm
        sel_env = hash((
            get(ENV, "JABR_CHOLESKY_SELECTOR", ""),
            get(ENV, "JABR_CHOLESKY_SELECTOR_DISABLE", ""),
        ),)
        auto_tag = (
            :auto_chol,
            ordering isa Symbol ? ordering : :auto,
            Int(supernode_min),
            Float64(relax_fill),
            model_parallel,
            dense_input,
            enabled,
            blas == :auto,
            sel_env,
        )
        hit = _cache_get(_AUTO_CHOL_CACHE, S, auto_tag)
        if hit !== nothing
            rec = hit::Tuple{Symbol,Any,Bool,Bool,Int,Bool,Bool}
            chosen_c = rec[1]::Symbol
            grid_c = rec[2]::Union{Nothing,GeometricGrid}
            checked_c = rec[3]::Bool
            bb_c = rec[5]::Int
            relax_c = rec[7]::Bool
            if chosen_c === :blocked
                an = _blocked_analyze(S, bb_c; ordering=_ord_norm)
                return blocked_cholesky(an; check=check, enabled=enabled, blas=blas)
            end
            p_c = _resolve_perm(S, ordering, perm; grid=grid_c, grid_checked=checked_c)
            ip_c = invperm(p_c)
            Ap_c = _permute_sym_cached(S, p_c, ip_c)
            sym_c = symbolic(
                Ap_c; supernode_min=supernode_min, relax=relax_c, relax_fill=relax_fill
            )
            return _cholesky_method(
                Ap_c,
                sym_c,
                p_c,
                chosen_c,
                enabled,
                check,
                tol,
                blas;
                dense_input=dense_input,
            )
        end
        dense_pattern = S.n >= 64 && nnz(S) * 2 >= S.n * S.n
        if dense_pattern
            # Sparse-backed dense patterns: prefer the blocked sparse Cholesky
            # when node blocks are detected (measured fastest sparse backend);
            # do not let the banded shortcut route them to simplicial.
            bd = _grid_block_size(S)
            if bd > 1
                _cache_put!(
                    _AUTO_CHOL_CACHE,
                    S,
                    auto_tag,
                    (:blocked, nothing, false, false, Int(bd), false, false),
                )
                return blocked_cholesky(
                    S,
                    bd;
                    check=check,
                    enabled=enabled,
                    blas=blas,
                    perm=explicit_p,
                    ordering=_ord_norm,
                )
            end
        end
        banded = dense_pattern ? false : _is_banded(S)
        if !banded
            grid = _detect_grid(S)
            grid_checked = true
        end
        b = if banded
            1
        elseif grid !== nothing
            scalar_grid = grid.dof == 1
            grid.dof
        else
            _detect_block_size(S; maxb=8)
        end
        if b > 1 &&
            _block_avg_degree(S, b) >= _BLOCK_MIN_AVG_DEGREE &&
            _block_avg_degree(S, b) * 4 <= S.n ÷ b
            if enabled && size(S, 1) < 4096
                # On smaller block-FEM meshes the blocked parallel scatter
                # costs more than it saves; serial mtl5 with relaxed
                # supernodes is the faster threaded-path choice.
                prefer_mtl5 = true
            else
                an = _blocked_analyze(S, b; ordering=_ord_norm) # COV_EXCL_LINE
                use_blocked = _blocked_worthwhile(an.symn)
                if !use_blocked && selector_ok
                    use_blocked =
                        _learned_blocked_decision(S, an.symn, b, model_parallel) === true
                end
                if use_blocked # COV_EXCL_LINE
                    _cache_put!(
                        _AUTO_CHOL_CACHE,
                        S,
                        auto_tag,
                        (:blocked, nothing, false, false, Int(b), false, false),
                    )
                    return blocked_cholesky( # COV_EXCL_LINE
                        an;
                        check=check,
                        enabled=enabled,
                        blas=blas,
                    )
                end
            end
        end
    end
    p = _resolve_perm(S, ordering, perm; grid=grid, grid_checked=grid_checked)
    ip = invperm(p)
    Ap = _permute_sym_cached(S, p, ip)
    # `:auto` relaxes supernodes (Ashcraft & Grimes, 1989) so the supernodal
    # decision sees the merged blocks a BLAS-3 backend would actually operate on,
    # rather than the width-1 fundamental supernodes a 3D-grid etree produces.
    # Relaxed supernodes help the block/FEM auto path, but on scalar 3-D grids
    # `:auto` chooses the serial right-looking mtl5 backend, where merging
    # supernodes adds dense padding and is measurably slower than the
    # fundamental supernodes.
    relax_auto = (mth == :auto ? !scalar_grid : relax)
    sym = symbolic(Ap; supernode_min=supernode_min, relax=relax_auto, relax_fill=relax_fill)
    chosen = mth
    if prefer_mtl5
        chosen = :mtl5
    elseif selector_ok && !scalar_grid && !banded
        heuristic = _auto_method(sym, model_parallel, false)
        if heuristic == :mtl5
            chosen = :mtl5
        else
            learned = _learned_scalar_method(S, sym, model_parallel; relaxed=true)
            learned !== nothing && (chosen = learned)
        end
    end
    if chosen == :auto
        # Scalar 3-D grids benefit from serial relaxed-supernode mtl5 once large
        # enough (threaded baspacho overhead is not worth it here); small 3-D
        # grids, 2-D scalar grids, banded matrices, and other fallbacks stay
        # simplicial. With an explicit custom permutation the automatic
        # grid/blocked heuristics are bypassed, but the backend selection may
        # still use the symbolic factor of A[p, p] (every scalar backend and
        # the dense backend honor `p`).
        chosen = if explicit_perm
            _auto_method(sym, enabled, dense_input)
        elseif scalar_grid && grid !== nothing && size(S, 1) >= 1000
            (model_parallel ? :baspacho : :mtl5)
        else
            :simplicial
        end
    end
    if auto_tag !== nothing
        _cache_put!(
            _AUTO_CHOL_CACHE,
            S,
            auto_tag,
            (chosen, grid, grid_checked, banded, 0, scalar_grid, relax_auto),
        )
    end
    return _cholesky_method(
        Ap, sym, p, chosen, enabled, check, tol, blas; dense_input=dense_input
    )
end

"""
    analyze(A; ordering = :auto, perm = nothing) -> CholeskyAnalysis

Perform the symbolic phase (ordering, permutation, elimination tree, symbolic
factorization, supernode detection) once, for reuse across multiple numeric
factorizations with the same sparsity pattern. `ordering` is as for `ldlt`
(`:auto` is the fill-reducing heuristic, `:amd` is plain AMD).

# Custom ordering
`perm = p` (1-based `p[new] = old`) or `ordering = p` fixes the permutation
used by every later `factorize(an, A)` / `ldlt(an, A)` call; `ordering =
:user` / `:custom` / `:perm` requires `perm`. The resolved permutation is
stored in `an.p` (also returned by `Jabr.perm(an)` / `Jabr.colperm(an)`),
and `refactorize`/`Factorize` reuse it unchanged. Invalid permutations throw
`ArgumentError`.
"""
function analyze(
    A::AbstractMatrix;
    ordering=:auto,
    perm=nothing,
    supernode_min::Int=16,
    relax::Bool=false,
    relax_fill::Real=0.3,
)
    S = _normalize(A)
    p = _ldlt_perm(S, ordering, perm)
    ip = invperm(p)
    Ap = _permute_sym_cached(S, p, ip)
    sym = symbolic(Ap; supernode_min=supernode_min, relax=relax, relax_fill=relax_fill)
    return CholeskyAnalysis(sym, p, ip, relax, Float64(relax_fill), supernode_min)
end

"""
    factorize(analysis, A; check = true, method = :auto, tol = 0.0, shift = 0.0)

Numeric Cholesky factorization reusing a precomputed `CholeskyAnalysis`.
`check`, `tol` and `shift` mirror `cholesky` (`check = false` returns a
`FailedSparseFactor` on failure; incomplete threshold / diagonal
regularization).
"""
function factorize(
    an::CholeskyAnalysis,
    A::AbstractMatrix;
    check::Bool=true,
    method::Symbol=:auto,
    parallel=:auto,
    tol::Real=0.0,
    shift::Real=0.0,
    blas=:auto,
)
    # `let`: the closure must not capture variables reassigned below
    # (they would be boxed, making the function type-unstable).
    check || return let blas = blas
        _unchecked(PosDefException, size(A, 1), eltype(A)) do
            return factorize(
                an,
                A;
                check=true,
                method=method,
                parallel=parallel,
                tol=tol,
                shift=shift,
                blas=blas,
            )
        end
    end
    blas = _resolve_blas(blas)
    tol < 0 && throw(ArgumentError("tol must be nonnegative"))
    S = _normalize(A)
    S = _shift_diag(S, shift)
    mth = _canonical_method(method)
    if tol > 0
        (mth == :simplicial || mth == :auto) || throw(
            ArgumentError(
                "tol > 0 (incomplete Cholesky) is supported only by method = :simplicial; got :$mth",
            ),
        )
        mth == :auto && (mth = :simplicial)
    end
    _check_parallel_method(parallel, mth, _CHOL_PARALLEL, "Cholesky")
    enabled = _resolve_parallel(parallel)
    model_parallel = enabled && Threads.nthreads() > 1
    dense_input = !(A isa SparseMatrixCSC) || A.dense
    banded = _is_banded(S)
    selector_ok =
        mth == :auto &&
        size(S, 1) > 64 &&
        !dense_input &&
        !banded &&
        tol == 0 &&
        blas == :auto &&
        an.supernode_min == 16 &&
        an.relax_fill == 0.3
    if mth == :blocked
        # The cached CholeskyAnalysis fixes A[p, p] and its symbolic factor;
        # the blocked backend builds its own node-level ordering, so it cannot
        # honor an analysis whose ordering may be custom. Explain the choice
        # instead of silently replacing the plan's permutation.
        throw(
            ArgumentError(
                "factorize(analysis, A) cannot use method = :blocked: the cached analysis fixes the ordering; use cholesky(A; method=:blocked, perm=...) directly or factorize with a scalar/dense method",
            ),
        )
    end
    Ap = _permute_sym_cached(S, an.p, an.ip)
    _validate_analysis_pattern(an.sym, Ap)
    chosen = mth
    if selector_ok
        heuristic = _auto_method(an.sym, model_parallel, false)
        if heuristic == :mtl5
            chosen = :mtl5
        else
            learned = _learned_scalar_method(S, an.sym, model_parallel; relaxed=an.relax)
            learned !== nothing && (chosen = learned)
        end
    end
    chosen == :auto && (chosen = :simplicial)
    return _cholesky_method(
        Ap, an.sym, an.p, chosen, enabled, check, tol, blas; dense_input=dense_input
    )
end

"""
    ldlt(A; check = true, method = :auto, ordering = :auto, perm = nothing, parallel = :auto, shift = 0.0)

Sparse LDLᵀ factorization `A ≈ L * D * L'` of a symmetric (possibly indefinite
or quasidefinite) matrix, with `L` unit lower-triangular and `D` diagonal of
1×1 blocks (no pivoting). The factor satisfies
`A[perm(F), perm(F)] ≈ L * D * L'` (or the Bunch–Kaufman pivot-augmented
permutation when pivoting is used); `Jabr.perm(F)` exposes it.

`A` must be Hermitian (real symmetric) by value; a plain matrix storing one
triangle or an unsymmetric matrix throws `ArgumentError` (use
`hermitian(A, uplo)`/`symmetric(A, uplo)` to factor from one triangle), as do
`Inf`/`NaN` entries and integer/rational element types. A factorization whose
finite input overflows throws `OverflowError`.

On the unpivoted backends a zero pivot throws `SingularException`; with
`check = false` the failure returns a [`FailedSparseFactor`](@ref) instead
(`issuccess(F) == false`), as `LinearAlgebra`. The Bunch–Kaufman backends
factor an exactly singular matrix (the zero pivots are counted by
`inertia(F)` and `rank(F)`); that factor has `issuccess(F) == false` (as
`LinearAlgebra.BunchKaufman`) and solving with it throws `SingularException`.

# `ordering` / custom order
- `:auto` (default) — the `cholesky` heuristic (natural order when banded,
  geometric nested dissection on a detected 2-D scalar grid, and on a
  vector-valued grid when it has lower fill, AMD otherwise). For a balanced
  KKT/saddle-point pattern with a structurally zero constraint block, it
  instead pairs each constraint with an adjacent variable and orders the
  condensed graph with AMD, avoiding delayed pivots in the pivoted backend.
- `:amd` — approximate minimum degree (`amd`) on the symmetric pattern,
  always.
- `:nd` / `:nested_dissection` — nested dissection (geometric on grid patterns).
- `:geo` / `:geometric_nested_dissection` — geometric nested dissection;
  requires a detected regular grid.
- `:natural` — natural column order.
- `perm = p` — explicit 1-based Julia permutation of length `n` with
  `p[new] = old`; overrides `ordering` and disables grid/KKT/automatic
  heuristics. `ordering = p` is an alias; `ordering = :user` / `:custom` /
  `:perm` requires `perm`. Applies to every method (simplicial/ngpeyton/
  baspacho/mtl5/bunch_kaufman/bunch_kaufman_reach/bunch_kaufman_supernodal);
  `Ap = A[p, p]` is factored in the requested order and the returned factor's
  permutation equals `p` up to numerical pivoting. Invalid permutations throw
  `ArgumentError`.

# `method`
- `:simplicial` — column-by-column left-looking.
- `:ngpeyton` (`:supernodal`, `:left`) — left-looking supernodal.
- `:baspacho` (`:multifrontal`) — multifrontal supernodal.
- `:mtl5` (`:right`) — right-looking supernodal.
- `:bunch_kaufman` (`:bk`) — simplicial with Bunch–Kaufman 1×1/2×2 pivoting.
- `:bunch_kaufman_supernodal` (`:pivoted`, `:bunch_kaufman_mf`) — multifrontal
  supernodal LDLᵀ with 1×1/2×2 Bunch–Kaufman pivoting and delayed pivots; use
  for symmetric indefinite systems (including zero-block KKT matrices).
- `:bunch_kaufman_reach` — reach-limited O(nnz(L)) variant of the simplicial
  Bunch–Kaufman backend.
- `:auto` — benchmark-informed selection: `:simplicial` for small, narrow, or
  banded factors; `:mtl5` for wide dense supernodes with low total fill (3-D
  grids and KKT saddle systems); and `:baspacho` only when the factor is dense
  (≥50% fill) and threading is enabled (serial `:mtl5` otherwise). When the
  unpivoted factorization hits a zero or non-finite pivot, or, for an
  indefinite matrix (e.g. zero-block or indefinite systems that need
  pivoting), a tiny pivot (`|d| ≤ √eps·max|A|`) or an element growth
  `max_k |d_k|·max_i |L_ik|²` above `1000·max|A|`, it is replayed with the
  pivoted multifrontal Bunch–Kaufman backend.

# `parallel`
- `:auto` — level-scheduled multithreading when `Threads.nthreads() > 1`
  (the `:ngpeyton`, `:baspacho` and `:mtl5` supernodal backends, and the
  threaded front updates of `:bunch_kaufman_supernodal`).
- `:none` / `false` — serial (single-threaded supernodal factorization).
- `true` — request the parallel path; a method without a threaded
  implementation (`:simplicial`, the simplicial/reach Bunch–Kaufman methods)
  throws an `ArgumentError` instead of silently running serially. `:auto`
  never throws (it may pick a serial backend).

# `shift`
- `ε ≥ 0` — factor `A + εI` instead of `A` (diagonal regularization), e.g. to
  make a semidefinite matrix well-posed; `0` (default) means no shift. A
  negative or non-finite `ε` throws `ArgumentError`; `ε` is converted to the
  matrix's (real) element type.
"""
function ldlt(
    A::Union{
        SparseMatrixCSC,
        SymmetricView{<:Any,<:SparseMatrixCSC},
        HermitianView{<:Any,<:SparseMatrixCSC},
    };
    check::Bool=true,
    method::Symbol=:auto,
    ordering=:auto,
    perm=nothing,
    supernode_min::Int=16,
    parallel=:auto,
    shift::Real=0.0,
    relax::Bool=false,
    relax_fill::Real=0.3,
    blas=:auto,
)
    # `let`: the closure must not capture variables reassigned below
    # (they would be boxed, making the function type-unstable).
    check || return let blas = blas
        _unchecked(SingularException, size(A, 1), eltype(A)) do
            return ldlt(
                A;
                method=method,
                ordering=ordering,
                perm=perm,
                supernode_min=supernode_min,
                parallel=parallel,
                shift=shift,
                relax=relax,
                relax_fill=relax_fill,
                blas=blas,
            )
        end
    end
    _check_parallel_method(parallel, _canonical_method(method), _LDLT_PARALLEL, "LDLᵀ")
    blas = _resolve_blas(blas)
    S = _normalize(A)
    S = _shift_diag(S, shift)
    p = _ldlt_perm(S, ordering, perm)
    ip = invperm(p)
    Ap = _permute_sym_cached(S, p, ip)
    sym = symbolic(Ap; supernode_min=supernode_min, relax=relax, relax_fill=relax_fill)
    return _ldlt_method(
        Ap, sym, p, _canonical_method(method), _resolve_parallel(parallel), blas
    )
end

# Numeric LDLᵀ reusing a precomputed symbolic analysis (refactorization).
function ldlt(
    an::CholeskyAnalysis,
    A::AbstractMatrix;
    check::Bool=true,
    method::Symbol=:auto,
    parallel=:auto,
    shift::Real=0.0,
    blas=:auto,
)
    # `let`: the closure must not capture variables reassigned below
    # (they would be boxed, making the function type-unstable).
    check || return let blas = blas
        _unchecked(SingularException, size(A, 1), eltype(A)) do
            return ldlt(an, A; method=method, parallel=parallel, shift=shift, blas=blas)
        end
    end
    _check_parallel_method(parallel, _canonical_method(method), _LDLT_PARALLEL, "LDLᵀ")
    blas = _resolve_blas(blas)
    S = _normalize(A)
    S = _shift_diag(S, shift)
    Ap = _permute_sym_cached(S, an.p, an.ip)
    _validate_analysis_pattern(an.sym, Ap)
    return _ldlt_method(
        Ap, an.sym, an.p, _canonical_method(method), _resolve_parallel(parallel), blas
    )
end

function _ldlt_method(
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    method::Symbol,
    enabled::Bool,
    blas::Symbol=:auto,
)
    m = method
    if m == :auto
        # Zero/missing-diagonal (KKT) patterns still try the cheapest
        # structural backend first; any zero pivot triggers a pivoted
        # Bunch–Kaufman replay (handled below), matching the runtime kernels.
        chosen = _auto_ldlt_method(sym, enabled)
        F = try
            _ldlt_backend(Ap, sym, p, chosen, enabled, blas)
        catch err
            err isa SingularException || rethrow()
            nothing
        end
        # An exactly zero pivot throws above; an unstable unpivoted factor
        # (see `_ldlt_unstable`) is replayed with pivoting too.
        if F === nothing || _ldlt_unstable(F, Ap)
            F = bunch_kaufman_supernodal_ldlt(Ap, sym, p, blas; parallel=enabled)
        end
        return _check_ldlt_finite(F)
    end
    return _check_ldlt_finite(_ldlt_backend(Ap, sym, p, m, enabled, blas))
end

function _ldlt_backend(
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    m::Symbol,
    enabled::Bool,
    blas::Symbol,
)
    if m == :simplicial
        return simplicial_ldlt(Ap, sym, p)
    elseif m == :ngpeyton
        return ngpeyton_ldlt(Ap, sym, p, enabled, blas)
    elseif m == :baspacho
        return baspacho_ldlt(Ap, sym, p, enabled, blas)
    elseif m == :mtl5
        return mtl5_ldlt(Ap, sym, p, blas; enabled=enabled)
    elseif m == :bunch_kaufman || m == :bunch_kaufman_static || m == :bunch_kaufman_naive
        return bunch_kaufman_ldlt(Ap, sym, p)
    elseif m == :bunch_kaufman_reach
        return bunch_kaufman_reach_ldlt(Ap, sym, p)
    elseif m == :bunch_kaufman_supernodal
        return bunch_kaufman_supernodal_ldlt(Ap, sym, p, blas; parallel=enabled)
    else
        throw(ArgumentError("unknown LDLᵀ method :$m"))
    end
end

# Pivots of the unpivoted LDLᵀ factors (the diagonal of `D`).
_ldlt_pivots(F::LdltSimplicialFactor) = getfield(F, :D)
function _ldlt_pivots(F::LdltFactor)
    d = Vector{eltype(F)}(undef, F.n)
    dg = F.diag
    i = 0
    @inbounds for j in eachindex(F.firstcol)
        w = F.lastcol[j] - F.firstcol[j] + 1
        base = F.diagptr[j]
        for k in 1:w
            d[i += 1] = dg[base + (k - 1) * (w + 1)]
        end
    end
    return d
end

# A finite input can still overflow during the factorization (an unbounded
# unpivoted multiplier, or `inv` of a subnormal pivot). An `Inf`/`NaN`
# multiplier always reaches a later pivot (`d_i -= |l_ik|²·d_k`, `d_k ≠ 0`),
# so checking the O(n) pivots detects it; the factor would otherwise be
# returned as a success and solve to NaN.
# A Bunch–Kaufman multiplier, though, need not reach a pivot: the 2×2 block
# `[0 s; s 0]` with a subnormal `s` has multipliers `1/s = Inf` whose update
# is skipped (multiplied by a zero entry), leaving finite pivots and an `Inf`
# in `L` (a NaN solve reported as a success). Its `L` is checked too (O(nnz)).
function _ldlt_pivots_finite(F::LdltBunchKaufmanFactor)
    return all(isfinite, F.Ddiag) &&
           all(isfinite, F.Dsub) &&
           all(isfinite, getfield(F, :L).nzval)
end
function _ldlt_pivots_finite(F::Union{LdltSimplicialFactor,LdltFactor})
    return all(isfinite, _ldlt_pivots(F))
end
function _check_ldlt_finite(F::AbstractLdlt)
    _ldlt_pivots_finite(F) || _throw_nonfinite_factor()
    return F
end

# Element growth above which an unpivoted LDLᵀ of an indefinite matrix is
# replayed with pivoting (see `_ldlt_unstable`).
const _LDLT_GROWTH_LIMIT = 1.0e3

# True when the unpivoted LDLᵀ factor `F` of `Ap` should not be trusted:
# - non-finite pivots (overflow, see `_ldlt_pivots_finite`);
# - for an indefinite matrix (pivots of both signs), a pivot that is tiny
#   relative to the largest entry of `Ap` (|d| ≤ √eps·max|A|), or an element
#   growth `max_k |d_k|·max_i |L_ik|²` above `_LDLT_GROWTH_LIMIT·max|A|`. The
#   backward error of `L·D·Lᵀ` is bounded by a multiple of
#   `eps·‖|L|·|D|·|L|ᵀ‖`, and the growth bounds the entries of `|L|·|D|·|L|ᵀ`
#   (up to a factor `n`); large growth makes the unpivoted factor several
#   orders of magnitude less accurate than the pivoted one.
# Definite factors (all pivots of one sign) are stable without pivoting and
# are always accepted (no O(nnz(L)) growth scan on the SPD path).
function _ldlt_unstable(F::Union{LdltSimplicialFactor,LdltFactor}, Ap::SparseMatrixCSC)
    RT = real(eltype(Ap))
    d = _ldlt_pivots(F)
    all(isfinite, d) || return true
    RT <: AbstractFloat || return false
    any(v -> real(v) > 0, d) && any(v -> real(v) < 0, d) || return false
    amax = _max_abs(Ap.nzval, zero(RT))  # `Ap` is finite (`_check_entries`)
    tol = sqrt(eps(RT)) * amax
    any(v -> abs(v) <= tol, d) && return true
    return _ldlt_growth_exceeds(F, convert(RT, _LDLT_GROWTH_LIMIT) * amax)
end
_ldlt_unstable(F::AbstractLdlt, Ap::SparseMatrixCSC) = false

# Compares `|d_k|·max_i |L_ik|²` (with the unit diagonal, so at least
# `|d_k|`) against `lim`, using `abs2` (no `sqrt` for complex entries) and
# branch-free maxima so the scans vectorize. The bound
# `max|D|·max|L|² ≤ lim` is checked first in flat passes; the per-column scan
# only runs when it fails.
# (`@fastmath max` vectorizes the reduction; the entries are finite here, the
# pivots having been checked and a non-finite multiplier reaching a pivot.)
function _max_abs2(v::AbstractVector, m::Real)
    @inbounds @simd for t in eachindex(v)
        m = @fastmath max(m, abs2(v[t]))
    end
    return m
end
function _max_abs(v::AbstractVector, m::Real)
    @inbounds @simd for t in eachindex(v)
        m = @fastmath max(m, abs(v[t]))
    end
    return m
end

function _ldlt_growth_exceeds(F::LdltSimplicialFactor, lim::Real)
    L = getfield(F, :L)
    D = getfield(F, :D)
    cp = L.colptr
    nz = L.nzval
    _max_abs(D, zero(lim)) * _max_abs2(nz, one(lim)) <= lim && return false
    @inbounds for j in 1:(L.n)
        m = one(lim)
        @simd for q in cp[j]:(cp[j + 1] - 1)
            a = abs2(nz[q])
            m = ifelse(a > m, a, m)
        end
        abs(D[j]) * m > lim && return true
    end
    return false
end

# Supernodal layout (see `LdltFactor`): per supernode a packed column-major
# w×w diagonal block (D on the diagonal, unit-lower L below) and an m×w
# off-diagonal block.
function _ldlt_growth_exceeds(F::LdltFactor, lim::Real)
    dg = F.diag
    od = F.offdiag
    dp = F.diagptr
    op = F.offptr
    fc = F.firstcol
    lc = F.lastcol
    # The diagonal blocks' upper triangles are included in the bound (only
    # making it more conservative).
    _max_abs(dg, zero(lim)) * max(_max_abs2(dg, one(lim)), _max_abs2(od, one(lim))) <=
    lim && return false
    @inbounds for j in eachindex(fc)
        w = lc[j] - fc[j] + 1
        mrows = (op[j + 1] - op[j]) ÷ w
        for k in 1:w
            base = dp[j] + (k - 1) * w
            m = one(lim)
            @simd for t in (base + k):(base + w - 1)
                a = abs2(dg[t])
                m = ifelse(a > m, a, m)
            end
            ob = op[j] + (k - 1) * mrows
            @simd for t in ob:(ob + mrows - 1)
                a = abs2(od[t])
                m = ifelse(a > m, a, m)
            end
            abs(dg[base + k - 1]) * m > lim && return true
        end
    end
    return false
end

struct LuAnalysis
    q::Vector{Int}    # fill-reducing column permutation (pattern-only)
    iq::Vector{Int}
    fill::Float64     # natural-fill ratio nnz(L+U)~nnz(chol(A∪A'))/n²
end

perm(an::LuAnalysis) = an.q
colperm(an::LuAnalysis) = an.q

"""
    lu(A; check = true, method = :auto, tol = 0.0, pivot = :full, shift = 0.0, ordering = :amd, perm = nothing, scale = true, parallel = :auto)

Sparse LU factorization of a square matrix, with `L` unit lower-triangular and
`U` upper-triangular. A (structurally or numerically) singular matrix throws
`SingularException`; with `check = false` the failure returns a
[`FailedSparseFactor`](@ref) instead (`issuccess(F) == false`), as
`LinearAlgebra`.

# `method`
- `:gilbert_peierls` — left-looking LU with partial pivoting (`A[p, q] ≈ L * U`).
- `:right_looking` (`:right`) — right-looking (fan-out) LU with partial pivoting.
- `:multifrontal` — multifrontal LU with partial pivoting (dense frontals).
- `:supernodal` — left-looking supernodal LU with partial pivoting.
- `:klu` — KLU-style block-triangular-form LU (`A[p, q]` block upper-triangular,
  with AMD ordering and Gilbert-Peierls factorization within each block).
- `:auto` (default) — benchmark-informed selection: `:gilbert_peierls` for
  small or low-fill sparse matrices and for matrices with a zero or missing
  diagonal entry, `:multifrontal`/`:supernodal` when the matrix is dense enough
  for BLAS-3 (`:supernodal` for large ones under threading), and `:dense` for a
  dense-backed operand. A real symmetric matrix with a positive diagonal is
  first tried with a supernodal Cholesky factorization split into `L·U`
  (symmetric ordering, so `F.p == F.q`, with no row pivoting needed for a
  positive-definite matrix); if that Cholesky attempt fails the matrix goes to
  the selection above. A sparse-backed matrix never routes to `:dense`; pass
  `method = :dense` explicitly for the LAPACK backend. `:auto` never throws for
  `parallel = true`: it may select a serial backend.

!!! warning "frontal backends on low-density grids"
    `:multifrontal` and `:supernodal` build dense frontals from the column
    elimination tree of `AᴴA`; on low-density grid/banded matrices this tree is
    a long chain whose frontals densify, so these backends can be 1–2 orders of
    magnitude slower than `:gilbert_peierls` and produce near-dense factors.
    They are intended for matrices that are already dense enough for the frontal
    BLAS-3 kernels to amortize. `:auto` routes low-density inputs to
    `:gilbert_peierls` (it never selects `:klu`; request it explicitly); reserve
    `:multifrontal`/`:supernodal` for dense or block-dense systems.

# `tol`
Magnitude threshold (relative to the pivot) for dropping entries of `L`
(KLU-style incomplete LU; `tol = 0` gives the exact factorization).

# `pivot` (multifrontal/supernodal only)
- `:full` (default) — dynamic partial pivoting over all rows of each frontal
  matrix (SuperLU-style).
- `:within` — confine pivoting to each supernode's diagonal block.

# `parallel`
- `:auto` — factor the independent same-level supernodes of `:multifrontal`
  (and the `:supernodal`/`:dense` panels) in parallel when
  `Threads.nthreads() > 1`. (The independent BTF diagonal blocks of `:klu` are
  factored one after another.)
- `:none` / `false` — serial.
- `true` — request the parallel path; `:gilbert_peierls`, `:right_looking` and
  `:klu` have no threaded implementation and throw an `ArgumentError` instead
  of silently running serially.

# `shift`
- `ε ≥ 0` — factor `A + εI` instead of `A` (diagonal regularization); `0`
  (default) means no shift. A negative or non-finite `ε` throws
  `ArgumentError`; `ε` is converted to the matrix's element type.

# `ordering` / custom order
For `:gilbert_peierls`, `:right_looking`, `:multifrontal`, `:supernodal`,
`:dense` and `:auto`, the column ordering applies to `A[:, q]`; the returned
factor has `A[F.p, F.q] ≈ L * U` and `Jabr.q(F) == F.q` (`Jabr.perm(F)`
is the row pivot permutation `F.p`).
- `:amd` (default) — approximate minimum degree on the pattern of `A ∪ A'`, to
  reduce fill in `L`/`U` (skipped when the natural order is already good).
- `:colamd` — column approximate minimum degree (AMD on the pattern of `AᴴA`).
- `:natural` — natural column order.
- `:auto` — alias for the default `:amd` heuristic.
- `perm = p` — explicit 1-based Julia column permutation of length `n` with
  `p[new] = old` (column `p[new]` of `A` becomes column `new` of `A[:, q]`);
  overrides `ordering` and disables the natural/banded/AMD heuristics. The
  returned factor's `q` equals `p` exactly for every non-KLU method. Invalid
  permutations throw `ArgumentError`.
- `ordering = p` — alias for `perm = p`; `ordering = :user` / `:custom` /
  `:perm` requires `perm = p`.
- `:klu` — block-triangular-form LU: the BTF row/column decomposition and
  pivoting are determined by the structure; `ordering = :natural` uses the
  natural order within each BTF diagonal block, `:amd` / `:auto` (default) uses
  per-block AMD, and `:colamd` is treated like `:amd` (KLU's analog is per-block
  AMD). An explicit `perm = p` (or `ordering = p` / custom symbol with `perm`)
  is honored as a **per-block preference order**: within every BTF diagonal
  block the columns are sequenced by their position in `p` (instead of
  automatic AMD). The exposed `F.q` remains the BTF column permutation and
  `F.blkiq` records the per-block inverse orders; use a non-KLU method if an
  exact global column ordering `q == p` is required.

# `scale`
- `true` (default) — sum scaling (Curtis & Reid 1972): factor
  `Â = R·A·C` where `R[i] ≈ 1/Σⱼ|A(i,j)|` and `C[j] ≈ 1/Σᵢ|R[i]·A(i,j)|` (the
  column sums of the row-scaled matrix; empty rows/columns unscaled), so the
  entries are O(1) whatever the magnitude of `A` and partial pivoting is
  numerically reliable. For floating-point types the factors are the powers
  of two within a factor 2 of these reciprocals (as LAPACK's `geequb`), so the
  scaling itself is exact. The symmetric positive-diagonal `:auto` path scales
  both sides by `≈ 1/√Σⱼ|A(i,j)|` instead, keeping `Â` symmetric. `F` stores
  `R` and `C` (`F.Rs` = `F.R`, as SparseArrays' `UmfpackLU`, and `F.C`) and
  `F \\ b` still solves `A x = b` exactly. See `condition(F)`.
- `false` — no scaling.
"""
function lu(
    A::Union{
        SparseMatrixCSC,
        SymmetricView{<:Any,<:SparseMatrixCSC},
        HermitianView{<:Any,<:SparseMatrixCSC},
    };
    check::Bool=true,
    method::Symbol=:auto,
    tol::Real=0.0,
    pivot::Symbol=:full,
    parallel=:auto,
    shift::Real=0.0,
    ordering=:amd,
    perm=nothing,
    scale::Bool=true,
    supernode_min::Int=16,
    blas=:auto,
)
    # `let`: the closure must not capture variables reassigned below
    # (they would be boxed, making the function type-unstable).
    check || return let A = A
        _unchecked(SingularException, size(A, 1), eltype(A)) do
            return lu(
                A;
                method=method,
                tol=tol,
                pivot=pivot,
                parallel=parallel,
                shift=shift,
                ordering=ordering,
                perm=perm,
                scale=scale,
                supernode_min=supernode_min,
                blas=blas,
            )
        end
    end
    # A symmetric/Hermitian view is materialized in O(nnz) up front (the
    # generic `SparseMatrixCSC(view)` conversion is O(n²)).
    A = _full_sparse(A)
    # Validate the ordering/permutation keywords even for `:klu`, whose
    # ordering semantics are per-BTF-block (see the docstring).
    _validate_ordering(
        ordering,
        perm,
        size(A, 1),
        (:amd, :auto, :colamd, :natural),
        "unknown LU column ordering :$ordering; use :amd, :colamd, :natural, :auto, or pass `perm`",
    )
    an = if method == :klu
        nothing
    elseif method == :dense &&
        !(ordering isa AbstractVector) &&
        (
            perm === nothing && ordering === :natural ||
            perm !== nothing && ordering in (:amd, :auto, :colamd, :natural)
        )
        n = size(A, 1)
        p = _normalized_perm_vec(ordering, perm, n)
        LuAnalysis(p, invperm(p), 1.0)
    else
        lu_analyze(A; ordering=ordering, perm=perm)
    end
    return lu_factorize(
        an,
        A;
        method=method,
        tol=tol,
        pivot=pivot,
        parallel=parallel,
        shift=shift,
        scale=scale,
        supernode_min=supernode_min,
        blas=blas,
        ordering=method == :klu ? ordering : nothing,
        perm=method == :klu ? perm : nothing,
    )
end

# Full CSC of a sparse symmetric/Hermitian view in O(nnz): the referenced
# triangle (as a lower triangle) plus the transpose (conjugate transpose, and a
# real diagonal, for a Hermitian view) of its strict part. Complex symmetric
# views are mirrored without conjugation.
_full_sparse(A::AbstractMatrix) = A
function _full_sparse(
    A::Union{SymmetricView{<:Any,<:SparseMatrixCSC},HermitianView{<:Any,<:SparseMatrixCSC}}
)
    herm = A isa HermitianView
    P = parent(A)
    size(P, 1) == size(P, 2) || throw(DimensionMismatch("matrix must be square"))
    P.dense && (P = SparseMatrixCSC(Matrix(P)))
    Lsrc = A.upper ? (herm ? adjoint(P) : transpose(P)) : P
    L = _tril(Lsrc, 0)  # a fresh copy
    if herm && eltype(L) <: Complex
        # A Hermitian view references only the real part of the diagonal.
        @inbounds for j in 1:(L.n), p in L.colptr[j]:(L.colptr[j + 1] - 1)
            L.rowval[p] == j && (L.nzval[p] = real(L.nzval[p]))
        end
    end
    Ls = _tril(L, -1)
    return L + (herm ? adjoint(Ls) : transpose(Ls))
end

function _dense_orderable_fill_half(A::AbstractMatrix, n::Int)
    n == 0 && return false
    thresh = (n * n) ÷ 2
    if A isa SparseMatrixCSC
        if A.dense
            A.triangular === :full || return false
            cnt = 0
            @inbounds for v in A.nzval
                if !iszero(v)
                    cnt += 1
                    cnt >= thresh && return true
                end
            end
            return cnt >= thresh
        end
        return length(A.nzval) >= thresh
    end
    cnt = 0
    @inbounds for v in A
        if !iszero(v)
            cnt += 1
            cnt >= thresh && return true
        end
    end
    return cnt >= thresh
end

"""
    lu_analyze(A; ordering = :amd, perm = nothing) -> LuAnalysis

Precompute the fill-reducing column ordering (the symbolic phase of the LU) once,
for reuse across multiple numeric `lu_factorize` calls with the same sparsity
pattern (e.g. a Newton iteration or a time-stepping loop). The ordering depends
only on the structure of `A`, so it is valid for any matrix values.

An explicit custom column permutation (`perm = p`, 1-based `p[new] = old`, or
`ordering = p` / `:user` + `perm`) is validated and stored in `an.q` / `an.iq`;
every `lu_factorize(an, A; method=...)` call then reuses that exact ordering.
The permutation `p` is also returned by `Jabr.colperm(an)`.
"""
function lu_analyze(A::AbstractMatrix; ordering=:amd, perm=nothing)
    A = _full_sparse(A)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("LU requires a square matrix"))
    # Dense fast path: a half-dense operand has natural LU fill n², so
    # `_lu_order_and_natfill`/`_lu_natfill` return the identity permutation and
    # any explicit permutation is already available; avoid materializing a
    # sparse CSC copy just to discover that (dominant overhead on dense Matrix
    # inputs). Orderings that could reorder (COLAMD) stay on the general path.
    if perm !== nothing ||
        ordering isa AbstractVector ||
        ordering in (:amd, :auto, :natural)
        if _dense_orderable_fill_half(A, n)
            _validate_ordering(
                ordering,
                perm,
                n,
                (:amd, :auto, :natural),
                "unknown LU column ordering :$ordering; use :amd, :colamd, :natural, :auto, or pass `perm`",
            )
            q = _normalized_perm_vec(ordering, perm, n)
            return LuAnalysis(q, invperm(q), n == 0 ? 0.0 : 1.0)
        end
    end
    S = A isa SparseMatrixCSC ? A : SparseMatrixCSC(A)
    S.dense && (S = SparseMatrixCSC(Matrix(S)))
    if perm === nothing && ordering isa Symbol
        tag = (:lu_analyze, ordering)
        hit = _cache_get(_LU_ANALYSIS_CACHE, S, tag)
        if hit !== nothing
            an = hit::LuAnalysis
            return LuAnalysis(copy(an.q), copy(an.iq), an.fill)
        end
        an = _lu_analyze_uncached(S, ordering, perm)
        _cache_put!(_LU_ANALYSIS_CACHE, S, tag, an)
        return LuAnalysis(copy(an.q), copy(an.iq), an.fill)
    end
    return _lu_analyze_uncached(S, ordering, perm)
end

function _lu_analyze_uncached(S::SparseMatrixCSC, ordering, perm)
    if perm === nothing && (ordering == :amd || ordering == :auto)
        q, nfill = _lu_order_and_natfill(S)
    else
        nfill = _lu_natfill(S)
        q = _resolve_lu_perm(S, size(S, 2), ordering, perm, nfill)
    end
    n = size(S, 1)
    return LuAnalysis(q, invperm(q), n == 0 ? 0.0 : nfill / (n * n))
end

"""
    lu_factorize(an::Union{LuAnalysis,Nothing}, A; method = :auto,
                 tol = 0.0, ...)

Numeric LU factorization reusing the column ordering precomputed by `lu_analyze`.
The remaining keyword arguments mirror `lu` (`check`, `method`, `tol`, `pivot`,
`parallel`, `shift`, `scale`, `supernode_min`). For `method = :klu`, the optional
`ordering`/`perm` keywords (1-based `p[new] = old`, validated) control the
per-BTF-block column preference order; without them KLU uses automatic
per-block AMD. For non-KLU methods the column ordering comes from `an.q`
(which already preserves any custom `perm` passed to `lu_analyze`).
An explicit `perm` always overrides `ordering` and invalid permutations throw
`ArgumentError`.
"""
function lu_factorize(
    an::Union{LuAnalysis,Nothing},
    A::AbstractMatrix;
    method::Symbol=:auto,
    tol::Real=0.0,
    pivot::Symbol=:full,
    parallel=:auto,
    shift::Real=0.0,
    scale::Bool=true,
    supernode_min::Int=16,
    blas=:auto,
    ordering=nothing,
    perm=nothing,
    check::Bool=true,
)
    # `let`: the closure must not capture variables reassigned below
    # (they would be boxed, making the function type-unstable).
    check || return let A = A, blas = blas, method = method
        _unchecked(SingularException, size(A, 1), eltype(A)) do
            return lu_factorize(
                an,
                A;
                method=method,
                tol=tol,
                pivot=pivot,
                parallel=parallel,
                shift=shift,
                scale=scale,
                supernode_min=supernode_min,
                blas=blas,
                ordering=ordering,
                perm=perm,
            )
        end
    end
    A = _full_sparse(A)
    _check_entries(A)
    _check_shift(shift)
    # Validate `pivot` for every method (only the frontal backends consume it)
    # so a misspelled strategy is never silently ignored.
    (pivot === :full || pivot === :within) ||
        throw(ArgumentError("unknown pivoting strategy :$pivot (use :full or :within)"))
    an === nothing ||
        length(an.q) == size(A, 2) ||
        throw(
            DimensionMismatch(
                "LU analysis is for $(length(an.q)) columns; got a $(size(A, 1))×$(size(A, 2)) matrix",
            ),
        )
    _check_parallel_method(parallel, method, (:multifrontal, :supernodal, :dense), "LU")
    blas = _resolve_blas(blas)
    if method == :dense
        n = size(A, 1)
        size(A, 2) == n || throw(DimensionMismatch("LU requires a square matrix"))
        an === nothing &&
            throw(ArgumentError("LU analysis is required for method = :dense"))
        Fd = nothing
        @static if _DENSE_BACKEND_ZIG_COMPILED
            if _effective_dense_backend(eltype(A)) === :zig
                Fd = _zig_dense_lu(A, an.q, scale, shift, pivot, blas)
            end
        end
        Fd === nothing && (Fd = _dense_lu_fast(A, an.q, scale, shift, blas))
        # A zero pivot throws, as on the sparse LU backends (`check = false`
        # turns it into a `FailedSparseFactor`).
        k = findfirst(iszero, _diag_of(Fd.U))
        k === nothing || throw(SingularException(k))
        return Fd
    end
    an === nothing &&
        method != :klu &&
        throw(
            ArgumentError(
                "LU analysis is required for method = :$method (only :klu accepts `nothing`)",
            ),
        )
    S = A isa SparseMatrixCSC ? A : SparseMatrixCSC(A)
    S.dense && (S = SparseMatrixCSC(Matrix(S)))
    dense_input = !(A isa SparseMatrixCSC) || A.dense
    size(S, 1) == size(S, 2) || throw(DimensionMismatch("LU requires a square matrix"))
    S = _shift_diag(S, shift)
    # Symmetric positive-definite fast path: an SPD matrix has an exact
    # Cholesky factorization, and Lc·Lcᵀ can be split into unit-lower/upper LU
    # factors, avoiding the conservative AᴴA supernode tree (which collapses to
    # a single huge dense front on symmetric PDE patterns). Attempted only for
    # real symmetric patterns/values up to roundoff; indefinite/singular
    # matrices fall back to the selected LU backend.
    T = eltype(S)
    zero_diag_lu = method == :auto && _has_zero_or_missing_diag(S)
    # `_is_banded` is also true for a fully stored dense pattern (its envelope
    # is below 2A-nnz), but a dense SPD pattern is exactly where the sparse
    # Cholesky-based symmetric path is fastest; only banded *low-fill* patterns
    # should skip it.
    n_lu = size(S, 1)
    sym_banded_skip = _is_banded(S) && nnz(S) * 2 < n_lu * n_lu
    sym_candidate =
        (T === Float64 || T === Float32) &&
        !dense_input &&
        tol == 0 &&
        method == :auto &&
        !zero_diag_lu &&
        !sym_banded_skip &&
        _all_diag_positive(S) &&
        _is_symmetric_roundoff(S)
    # Sum scaling (KLU's default; Davis & Natarajan 2010): factor Â = R·A·C with
    # unit row/column sums so partial pivoting picks numerically reliable pivots.
    # The factor stores R and C, and the solve applies them (b ← R·b, x ← C·x).
    if scale
        if sym_candidate
            # The same scaling on both sides so symmetric entries stay
            # bit-identical under the mirrored scaling.
            R = _lu_scale_symmetric(S)
            Cs = copy(R)
            S = _scale_matrix_symmetric(S, R)
        else
            R, Cs = _lu_scale(S)
        end
    else
        R = Cs = fill!(Vector{eltype(S)}(undef, size(S, 1)), one(eltype(S)))
    end
    if method == :klu
        # KLU chooses the BTF block-triangular decomposition itself. The
        # ordering keywords control the column order inside each diagonal block
        # (see `lu` docs): default/AMD uses per-block AMD, `:natural` preserves
        # the block order, and an explicit `perm` is applied as a per-block
        # preference order.
        if scale && !sym_candidate
            S = _scale_matrix(S, R, Cs)
        end
        kord = ordering === nothing ? :amd : ordering
        kperm = perm
        klu_n = size(S, 1)
        _validate_ordering(
            kord,
            kperm,
            klu_n,
            (:amd, :auto, :colamd, :natural),
            "unknown KLU column ordering :$kord; use :amd, :auto, :colamd, :natural, or pass `perm`",
        )
        return klu_factor(
            S, tol, _resolve_parallel(parallel), R, Cs; ordering=kord, perm=kperm
        )
    end
    q = an.q
    if sym_candidate
        try
            ipq = invperm(q)
            Sq = _permute_sym_cached(S, q, ipq)
            symq = symbolic(Sq; supernode_min=16, relax=true, relax_fill=0.5)
            Fc = baspacho_cholesky(Sq, symq, q, _resolve_parallel(parallel), true, blas)
            Lf = _chol_supernodal_to_lu(Fc, size(S, 1))
            return LuFactor(Lf.L, Lf.U, Lf.p, Lf.ip, Lf.q, Lf.iq, R, Cs)
        catch err
            err isa PosDefException || rethrow()
        end
    end
    # The static-diagonal symmetric-pattern LU shortcut was measured slower
    # than both Gilbert-Peierls (low-fill grids/bands) and multifrontal/supernodal
    # (high-fill patterns) over the benchmarked matrix families; let the
    # threshold-based auto selector below choose instead.
    # For the non-symmetric backends combine sum scaling and column permutation
    # into a single sparse pass (S is still unscaled unless the symmetric
    # Cholesky attempt above already scaled it).
    Aq = if scale && !sym_candidate
        _scale_permute_columns_cached(S, R, Cs, q)
    else
        _permute_columns_cached(S, q)
    end
    if method == :auto
        method = if zero_diag_lu
            :gilbert_peierls
        else
            _auto_lu_method(Aq, an.fill, _resolve_parallel(parallel), dense_input)
        end
    end
    if method == :gilbert_peierls
        hint = an === nothing ? 0 : round(Int, an.fill * size(Aq, 1)^2)
        F = gilbert_peierls_lu(Aq, tol, q; hint=hint)
    elseif method == :dense
        F = dense_lu(Aq, tol, q, blas)
    elseif method == :right_looking || method == :right
        F = right_looking_array_lu(Aq, tol, q)
    elseif method == :multifrontal
        F = _with_blas(
            () -> multifrontal_lu(
                Aq, tol, pivot, q; supernode_min=supernode_min, parallel=parallel
            ),
            _super_blas_single(blas),
        )
    elseif method == :supernodal
        F = _with_blas(
            () -> supernodal_lu(
                Aq,
                tol,
                pivot,
                q;
                supernode_min=supernode_min,
                enabled=_resolve_parallel(parallel),
            ),
            _super_blas_single(blas),
        )
    else
        throw(ArgumentError("unknown LU method :$method"))
    end
    return LuFactor(F.L, F.U, F.p, F.ip, F.q, F.iq, R, Cs)
end

"""
    qr(A; method = :auto, ordering = :colamd, perm = nothing, rtol = nothing, full = false,
       pivot = :none)

Sparse QR factorization `A[:,q] ≈ Q * R` of an `m×n` matrix (with `m ≥ n`).
`Q` is stored implicitly as Householder reflections; `R` is `n×n`
upper-triangular (`m×n` when `full = true`). `F \\ b` computes the least-squares
solution. The factor is of `A[:, q]` where `q = Jabr.perm(F)`; if an explicit
1-based column permutation `p[new] = old` of length `n` is supplied, `q == p`
exactly for every backend (including `:dense`, `:simplicial`, `:multifrontal`,
`:supernodal`, and `:rank_revealing`).

For a **wide** matrix (`m < n`) the QR of `Aᴴ` (equivalently the LQ of `A`) is
returned as a `WideQrFactor`: `(A[:,q])ᴴ = Q * R` (the conjugate transpose; `ᵀ`
for real `A`) with `Q` `n×m` orthonormal and
`R` `m×m` upper-triangular, and `F \\ b` computes the minimum-norm least-squares
solution (`A⁺ b`). The same `method`/`ordering`/`perm`/`rtol`/`full` keywords
apply (`:colamd` is treated as `:natural`, since a column reordering of `A` does
not change the thin `R` of the QR of `Aᴴ`); explicit `perm` is a column
permutation of `A` (length `n`, `q == perm(F)`), and `pivot = :rank_revealing`
is not supported for wide input (use `rtol`).

# `method`
- `:simplicial` — column-by-column left-looking Householder QR
  (George–Heath).
- `:multifrontal` — multifrontal Householder QR.
- `:supernodal` — left-looking supernodal Householder QR.
- `:dense` — dense Householder QR on the materialized matrix (dense-backed
  triangular `V`/`R`), for dense `BlasFloat` inputs.
- `:auto` — benchmark-informed selection: `:dense` for a dense operand (dense
  `BlasFloat` `AbstractMatrix` or dense-backed `SparseMatrixCSC`), `:supernodal`
  for large sparse `BlasFloat` patterns with enough fill for compact-WY BLAS-3
  fronts, and `:simplicial` otherwise. A sparse-backed matrix never routes to
  `:dense`; pass `method = :dense` explicitly for the dense backend.

# `ordering`
- `:colamd` (default) — column approximate minimum degree (AMD on the pattern
  of `AᴴA`), to reduce fill in `R` (the fill-reducing column ordering, the
  analog of `lu`'s `:colamd`).
- `:natural` — natural column order.
- `:auto` — alias for the default `:colamd` heuristic.
- `perm = p` — explicit 1-based Julia column permutation of length `n` with
  `p[new] = old` (column `p[new]` of `A` becomes column `new` of `A[:, q]`).
  Overrides `ordering` and disables automatic COLAMD ordering; the returned
  `F.q` equals `p`. `ordering = p` is an alias; `ordering = :user` / `:custom`
  / `:perm` requires `perm`. Invalid permutations (length ≠ n, non-permutation)
  throw `ArgumentError` before any backend runs.

# `rtol`
Rank-revealing relative tolerance: a column with `|R[j,j]| ≤ rtol·max|diag(R)|`
is treated as rank-deficient (counted out of `rank(F)`; with any deficient
column `F \\ b` returns the minimum-norm least-squares solution).
- `nothing` (default) — with `pivot = :rank_revealing`, the LinearAlgebra-style
  tolerance `min(m, n)·eps(real(T))` (relative to `|R[1,1]| = max|diag(R)|` of
  the pivoted factor, as `LinearAlgebra.rank`); without pivoting, `0`.
- `0` — exact rank detection (only exactly zero pivots are deficient).
- `rtol > 0` — the given relative threshold. Negative or `NaN` values throw.

# `full`
- `false` (default) — thin/economy QR: `R` is `n×n`.
- `true` — full QR: `R` is `m×n` (padded with zero rows) and `Q` is `m×m`.

# Properties
As `LinearAlgebra.QRPivoted` / SparseArrays' `QRSparse`: `F.Q` (implicit
unitary operator), `F.R`, `F.p` = `F.pcol` (column permutation; also `F.q` and
`Jabr.q(F)`) and `F.prow` (identity: `Q` absorbs the internal row ordering),
with `F.Q * F.R ≈ A[F.prow, F.pcol]` (thin `R`: the first `n` columns of `Q`).

# `parallel`
- `:none` (default) / `false` — serial.
- `:auto` — threaded compact-WY kernels of the `:supernodal` backend when
  `Threads.nthreads() > 1`.
- `true` — request the parallel path; explicitly requested serial-only kernels
  (`:simplicial`, rectangular `:multifrontal`, `:dense`,
  `pivot = :rank_revealing`) throw an `ArgumentError` instead of silently
  running serially. `method = :auto` never throws (it may pick a serial kernel).

# `pivot`
Numerical column pivoting (the analog of `lu`'s row `pivot`), independent of the
static `ordering` above:
- `:none` (default) — no numerical column pivoting; columns are ordered by
  `ordering` (fill-reducing COLAMD by default).
- `:rank_revealing` — Businger–Golub column pivoting: each step pivots the
  remaining column of largest norm into place, so `|R[j,j]|` is (approximately)
  monotonically non-increasing and the numerical rank is revealed by the `R`
  diagonal. The resulting `q` is the rank-revealing permutation, so `rank` is
  exact with `rtol` and the deficient columns are exactly the trailing ones.
  `method` chooses the kernel (dense/sparse) only; an explicit `perm = p`
  (or `ordering = p` / `:user` + `perm`) supplies the **initial** column order
  before pivoting and the returned `F.q` is the composed permutation
  `p[q_pivot]`; with no explicit permutation the natural initial order is
  used. Invalid permutations are rejected with `ArgumentError`.
"""
function qr(
    A::Union{
        SparseMatrixCSC,
        SymmetricView{<:Any,<:SparseMatrixCSC},
        HermitianView{<:Any,<:SparseMatrixCSC},
    };
    method::Symbol=:auto,
    ordering=:colamd,
    perm=nothing,
    rtol::Union{Real,Nothing}=nothing,
    full::Bool=false,
    pivot::Symbol=:none,
    blas=:auto,
    parallel=:none,
)
    blas = _resolve_blas(blas)
    parallel_enabled = _resolve_parallel(parallel)
    m, n = size(A)
    _check_entries(A)
    dense_input = !(A isa SparseMatrixCSC) || A.dense
    pivot in (:none, :rank_revealing) ||
        throw(ArgumentError("unknown QR pivot :$pivot; use :none or :rank_revealing"))
    rtol = _resolve_qr_rtol(rtol, pivot, eltype(A), m, n)
    if m < n
        # Wide (`m < n`): the complete factorization is the QR of `Aᵀ` (the LQ of
        # `A`), returned as a `WideQrFactor` whose `\\` is the minimum-norm
        # least-squares solve. See `qr/wide.jl` / the Zig `qr_core.qrWide`.
        pivot === :none || throw(
            ArgumentError(
                "rank-revealing pivoting (`pivot = :rank_revealing`) is not supported " *
                "for wide (m < n) QR; pass `rtol` instead",
            ),
        )
        wm = (method == :auto && dense_input) ? :dense : method
        if wm == :dense &&
            (method == :dense || (method == :auto && dense_input)) &&
            dense_input &&
            m > 0 &&
            n > 0
            _serial_method(parallel, method, "the dense QR")
            return _dense_wide_qr(
                A; method=wm, ordering=ordering, perm=perm, rtol=rtol, full=full, blas=blas
            )
        end
        S = A isa SparseMatrixCSC ? A : SparseMatrixCSC(A)
        return wide_qr(
            S;
            method=wm,
            ordering=ordering,
            perm=perm,
            rtol=rtol,
            full=full,
            blas=blas,
            parallel=parallel,
        )
    end
    if pivot === :rank_revealing
        # Column pivoting determines the numerical pivot order dynamically; an
        # explicit `perm` (or ordering vector) is honored as the **initial**
        # column order before pivoting, and the returned `F.q` is the composed
        # permutation (`A[:, F.q] = Q R`). Without an explicit permutation the
        # existing default (natural initial order) is unchanged.
        _validate_ordering(
            ordering,
            perm,
            n,
            (:colamd, :natural, :auto),
            "unknown QR column ordering :$ordering; use :colamd, :natural, :auto, or pass `perm`",
        )
        _, initial_perm = _normalize_order(ordering, perm, n)
        S = A isa SparseMatrixCSC ? A : SparseMatrixCSC(A)
        S.dense && (S = SparseMatrixCSC(Matrix(S)))
        _resolve_serial(parallel, "rank-revealing QR")
        return rank_revealing_qr(S; rtol=rtol, full=full, initial_perm=initial_perm)
    end
    # Validate `ordering`/`perm` before the dense fast path below (which
    # returns before `_resolve_qr_perm`), so an invalid keyword always throws
    # regardless of the backend taken (see `_validate_ordering`).
    _validate_ordering(
        ordering,
        perm,
        n,
        (:colamd, :natural, :auto),
        "unknown QR column ordering :$ordering; use :colamd, :natural, :auto, or pass `perm`",
    )
    explicit_perm = _has_explicit_perm(ordering, perm)
    dense_auto =
        method == :auto &&
        dense_input &&
        eltype(A) <: BlasFloat &&
        _dense_qr_fill_half(A, m, n)
    if method == :dense || dense_auto
        # Dense fast path: resolve q and materialize A[:, q] directly as a
        # dense working matrix, skipping the dense→CSC→dense round trip.
        q = nothing
        if explicit_perm
            _, q = _normalize_order(ordering, perm, n)
        elseif ordering === :natural
            q = collect(1:n)
        elseif ordering in (:colamd, :auto) && (dense_auto || _dense_qr_fill_half(A, m, n))
            q = collect(1:n)
        end
        if q !== nothing
            _serial_method(parallel, method, "the dense QR")
            M = _dense_permuted_copy(A, q)
            @static if _DENSE_BACKEND_ZIG_COMPILED
                if _effective_dense_backend(eltype(M)) === :zig
                    Fz = _zig_dense_qr(M, q, rtol, full, pivot, blas)
                    Fz === nothing || return Fz
                end
            end
            return _dense_qr_factor!(M, q; rtol=rtol, full=full, blas=blas)
        end
    end
    S = A isa SparseMatrixCSC ? A : SparseMatrixCSC(A)
    mth = method == :auto ? _auto_qr_method(S, false, dense_input) : method
    if mth != :dense && S.dense
        S = SparseMatrixCSC(Matrix(S))
    end
    if mth == :dense &&
        method == :auto &&
        !explicit_perm &&
        ordering in (:colamd, :auto, :natural)
        # Dense (or half-dense) input without an explicit permutation: skip the
        # colamd ordering (whose `_qr_natural_fill` guard is cubic on a dense
        # pattern) and go straight to the dense Householder backend.
        _serial_method(parallel, method, "the dense QR")
        return dense_qr(S, collect(1:n); rtol=rtol, full=full, blas=blas)
    end
    q = _resolve_qr_perm(S, n, ordering, perm)
    C = _permute_columns_cached(S, q)
    if mth == :dense
        _serial_method(parallel, method, "the dense QR")
        return dense_qr(C, q; rtol=rtol, full=full, blas=blas)
    end
    rect_mf = mth == :multifrontal && C.m != C.n
    sym = qr_symbolic(C; counts_only=(mth != :simplicial && !rect_mf))
    single_blas = _super_blas_single(blas)
    if mth == :multifrontal
        # Rectangular fronts are tall/narrow (or wide via transpose); the
        # simplicial Householder reach kernel is faster there. Square patterns
        # share the compressed supernodal frontal engine.
        rect_mf && _serial_method(parallel, method, "the rectangular multifrontal QR")
        rect_mf && return _with_blas(
            () -> simplicial_qr(C, sym, q; rtol=rtol, full=full), single_blas
        )
        return _with_blas(
            () -> supernodal_qr(C, sym, q; rtol=rtol, full=full, enabled=parallel_enabled),
            single_blas,
        )
    elseif mth == :simplicial
        # Large square sparse patterns (2-D/3-D grids, dense square) benefit
        # from the compact-WY supernodal engine; tall/rectangular, banded and
        # small patterns keep the simplicial kernel. Only an `:auto` choice
        # is rerouted: an explicit `method = :simplicial` runs the simplicial
        # kernel (and `parallel = true` with it throws, as documented).
        can_route =
            method === :auto &&
            (eltype(C) === Float32 || eltype(C) === Float64) &&
            C.m == C.n &&
            ((C.n >= 128 && nnz(C) >= 4 * C.n) || (C.n >= 96 && nnz(C) * 2 >= C.m * C.n))
        can_route && return _with_blas(
            () -> supernodal_qr(C, sym, q; rtol=rtol, full=full, enabled=parallel_enabled),
            single_blas,
        )
        _serial_method(parallel, method, "the simplicial QR")
        return _with_blas(() -> simplicial_qr(C, sym, q; rtol=rtol, full=full), single_blas)
    elseif mth == :supernodal
        return _with_blas(
            () -> supernodal_qr(C, sym, q; rtol=rtol, full=full, enabled=parallel_enabled),
            single_blas,
        )
    else
        throw(ArgumentError("unknown QR method :$mth"))
    end
end

# Default rank-revealing tolerance, following LinearAlgebra's `rank`/`pinv`
# convention `min(m, n)·eps(real(T))` relative to the largest pivot: for the
# column-pivoted factor `max|diag(R)| = |R[1,1]|`.
function _qr_default_rtol(::Type{T}, m::Int, n::Int) where {T}
    return Float64(min(m, n) * eps(float(real(T))))
end

# `rtol = nothing` selects the default: the LinearAlgebra-style tolerance for
# `pivot = :rank_revealing`, exact (`0`) detection otherwise. An explicit
# `rtol` (including `0` for exact detection) is used as given.
function _resolve_qr_rtol(rtol, pivot::Symbol, ::Type{T}, m::Int, n::Int) where {T}
    if rtol === nothing
        return pivot === :rank_revealing ? _qr_default_rtol(T, m, n) : 0.0
    end
    (isnan(rtol) || rtol < 0) &&
        throw(ArgumentError("rtol must be a nonnegative number; got $rtol"))
    return rtol
end

function _resolve_qr_perm(S::SparseMatrixCSC, n::Int, ordering, perm)
    ord, p = _normalize_order(ordering, perm, n)
    p !== nothing && return p
    ord === :natural && return collect(1:n)
    (ord === :colamd || ord === :auto) && return colamd(S)
    return throw(
        ArgumentError(
            "unknown QR column ordering :$ord; use :colamd, :natural, :auto, or pass `perm`"
        ),
    )
end

"""
    QrAnalysis

Pattern-only QR/LQ refactorization plan returned by [`qr_analyze`](@ref).
Stores the resolved static column permutation `q` (1-based `q[new] = old`,
also returned by `Jabr.perm(an)` / `Jabr.colperm(an)`), the analysis
ordering/pivot/rtol/full/method options, and the matrix dimensions. For
rank-revealing QR, `q` is the fixed initial column order passed to each
refactorization (numerical pivoting is recomputed). `qr_factorize(an, A)`
reuses `q` exactly.
"""
struct QrAnalysis
    m::Int
    n::Int
    q::Vector{Int}
    ordering::Symbol
    pivot::Symbol
    rtol::Float64
    full::Bool
    method::Symbol
end
perm(an::QrAnalysis) = an.q
colperm(an::QrAnalysis) = an.q

"""
    qr_analyze(A; ordering = :colamd, perm = nothing, rtol = nothing, full = false,
               pivot = :none, method = :auto) -> QrAnalysis

Pattern-only symbolic/order analysis for QR/LQ refactorization. Resolves and
stores the column permutation (explicit `perm = p` 1-based `p[new] = old`, or
`:colamd`/`:natural`/`:auto`; for wide inputs `:colamd` is treated as
`:natural`), plus the rank-revealing tolerance/full/pivot options and the QR
backend `method`. For `pivot = :rank_revealing`, `perm` is the stored initial
column order (identity when no explicit permutation is supplied) and numerical
pivoting is recomputed during each refactorization. Invalid permutations throw
`ArgumentError`; rank-revealing pivoting is rejected for wide input.

`ordering = p` (integer permutation vector) is an alias for `perm = p`;
`ordering = :user` / `:custom` / `:perm` requires `perm`. The returned plan's
permutation is exposed by `Jabr.perm(an)` / `Jabr.colperm(an)`.
"""
function qr_analyze(
    A::AbstractMatrix;
    ordering=:colamd,
    perm=nothing,
    rtol::Union{Real,Nothing}=nothing,
    full::Bool=false,
    pivot::Symbol=:none,
    method::Symbol=:auto,
)
    method in (:auto, :simplicial, :multifrontal, :supernodal, :dense) ||
        throw(ArgumentError("unknown QR method :$method"))
    S = A isa SparseMatrixCSC ? A : SparseMatrixCSC(A)
    m, n = size(S)
    pivot in (:none, :rank_revealing) ||
        throw(ArgumentError("unknown QR pivot :$pivot; use :none or :rank_revealing"))
    rtol = _resolve_qr_rtol(rtol, pivot, eltype(S), m, n)
    if pivot === :rank_revealing && m < n
        throw(
            ArgumentError(
                "rank-revealing pivoting (`pivot = :rank_revealing`) is not supported for wide (m < n) QR; pass `rtol` instead",
            ),
        )
    end
    _validate_ordering(
        ordering,
        perm,
        n,
        (:colamd, :natural, :auto),
        "unknown QR column ordering :$ordering; use :colamd, :natural, :auto, or pass `perm`",
    )
    ord, p = _normalize_order(ordering, perm, n)
    q = if pivot === :rank_revealing
        p === nothing ? collect(1:n) : p
    elseif m < n
        eff = (ord === :colamd || ord === :auto) ? :natural : ord
        _resolve_qr_perm(S, n, eff, p)
    else
        _resolve_qr_perm(S, n, ord, p)
    end
    return QrAnalysis(m, n, q, ord, pivot, Float64(rtol), full, method)
end

"""
    qr_factorize(an::QrAnalysis, A; method = an.method, rtol = an.rtol,
                 full = an.full, pivot = an.pivot, blas = :auto) -> QrFactor/WideQrFactor

Numeric QR/LQ refactorization reusing a `QrAnalysis` from [`qr_analyze`](@ref).
The stored column permutation is passed as an explicit custom ordering so the
numeric factorization honors it exactly (or, for rank-revealing QR, uses it as
the fixed initial column order before numerical pivoting). Dimensions must
match the analyzed matrix.
"""
function qr_factorize(
    an::QrAnalysis,
    A::AbstractMatrix;
    method::Symbol=an.method,
    rtol::Real=an.rtol,
    full::Bool=an.full,
    pivot::Symbol=an.pivot,
    blas=:auto,
)
    size(A) == (an.m, an.n) || throw(
        DimensionMismatch(
            "QR analysis is for a $(an.m)×$(an.n) matrix; got $(size(A,1))×$(size(A,2))"
        ),
    )
    if pivot === :rank_revealing
        return qr(
            A;
            method=method,
            ordering=:user,
            perm=an.q,
            pivot=:rank_revealing,
            rtol=rtol,
            full=full,
            blas=blas,
        )
    end
    return qr(
        A;
        method=method,
        ordering=:user,
        perm=an.q,
        rtol=rtol,
        full=full,
        pivot=:none,
        blas=blas,
    )
end

function _resolve_lu_perm(
    S::SparseMatrixCSC, n::Int, ordering, perm, nfill::Int=_lu_natfill(S)
)
    ord, p = _normalize_order(ordering, perm, n)
    p !== nothing && return p
    if ord === :natural
        return collect(1:n)
    elseif ord === :colamd
        return colamd(S)
    elseif ord === :amd || ord === :auto
        return _lu_order(S, nfill)
    else
        throw(
            ArgumentError(
                "unknown LU column ordering :$ord; use :amd, :colamd, :natural, :auto, or pass `perm`",
            ),
        )
    end
end

# Permute the columns of S: result[r, k] = S[r, q[k]]
function _permute_columns(S::SparseMatrixCSC, q::Vector{Int}; parallel=:none)
    m, n = size(S)
    ident = true
    @inbounds for k in 1:n
        if q[k] != k
            ident = false
            break
        end
    end
    ident && return S
    if S.dense
        M = Matrix(S)
        P = M[:, q]
        return SparseMatrixCSC{eltype(P)}(:full, m, n, vec(P))
    end
    colptr = fill!(Vector{Int}(undef, n + 1), zero(Int))
    @inbounds for k in 1:n
        c = q[k]
        colptr[k + 1] = colptr[k] + (S.colptr[c + 1] - S.colptr[c])
    end
    rowval = fill!(Vector{Int}(undef, colptr[n + 1]), zero(Int))
    nzval = fill!(Vector{eltype(S)}(undef, colptr[n + 1]), zero(eltype(S)))
    enabled = _resolve_parallel(parallel)
    # Each output column writes its own contiguous region.
    _parfor(1:n, enabled; min_elems=1) do k
        c = q[k]
        @inbounds for p in S.colptr[c]:(S.colptr[c + 1] - 1)
            idx = colptr[k] + (p - S.colptr[c]) + 1
            rowval[idx] = S.rowval[p]
            nzval[idx] = S.nzval[p]
        end
    end
    colptr .+= 1
    return _csc_sort_rows!(m, n, colptr, rowval, nzval)
end

# ---------------------------------------------------------------------------
# Method ranking (benchmark helper)
# ---------------------------------------------------------------------------

const _CHOLESKY_METHODS = (:simplicial, :ngpeyton, :baspacho, :mtl5, :blocked)
const _LDLT_METHODS = (
    :simplicial, :ngpeyton, :baspacho, :mtl5, :bunch_kaufman, :bunch_kaufman_supernodal
)
const _LU_METHODS = (:gilbert_peierls, :right_looking, :multifrontal, :supernodal, :klu)
const _QR_METHODS = (:simplicial, :multifrontal, :supernodal)
const _LQ_METHODS = (:simplicial, :multifrontal, :supernodal)

"""
    rank_methods(A; op = :cholesky, reps = 3, kwargs...) -> Vector{NamedTuple}

Benchmark every method of a factorization on `A` and return them sorted by
minimum factorization time (fastest first). `op` is `:cholesky`, `:ldlt`,
`:lu`, `:qr`, or `:lq`; `reps` is the number of timed runs after one warmup;
remaining `kwargs` are forwarded to the factorization (e.g. `ordering`, `tol`,
`perm`, `check`). Each element is `(method, t_min, t_median)` with times in
seconds.

```julia
rank_methods(A; op = :lu)          # sort LU backends by speed
rank_methods(A; op = :cholesky, ordering = :natural)
rank_methods(A; op = :ldlt)        # includes :bunch_kaufman (alias :bk)
rank_methods(A; op = :lq)          # LQ backends (same methods as :qr)
```
"""
function rank_methods(A::AbstractMatrix; op::Symbol=:cholesky, reps::Int=3, kwargs...)
    op in (:cholesky, :ldlt, :lu, :qr, :lq) ||
        throw(ArgumentError("op must be :cholesky, :ldlt, :lu, :qr, or :lq"))
    methods = if op == :cholesky
        _CHOLESKY_METHODS
    elseif op == :ldlt
        _LDLT_METHODS
    elseif op == :lu
        _LU_METHODS
    elseif op == :qr
        _QR_METHODS
    else
        _LQ_METHODS
    end
    f = if op == :cholesky
        cholesky
    elseif op == :ldlt
        ldlt
    elseif op == :lu
        lu
    elseif op == :qr
        qr
    else
        lq
    end
    out = NamedTuple[]
    for m in methods
        run = () -> f(A; method=m, kwargs...)
        run()                                   # warmup
        ts = [@elapsed run() for _ in 1:reps]
        push!(out, (method=m, t_min=minimum(ts), t_median=sort(ts)[(reps + 1) ÷ 2]))
    end
    sort!(out; by=r -> r.t_min)
    return out
end

# ---------------------------------------------------------------------------
# Refactorization: reuse the symbolic analysis across re-factorizations
# ---------------------------------------------------------------------------

"""
    Refactorization(A; method = :cholesky, ...) -> R

Cache the symbolic analysis (ordering + symbolic factor pattern) of the sparse
matrix `A` once, so a sequence of matrices sharing `A`'s sparsity pattern — the
Newton steps of an optimization loop, the stiffness matrices across topology-
optimization iterations, a time-stepping sequence — can be re-factorized paying
only the numeric phase.

    R = Refactorization(A; method = :lu, ordering = :amd)
    u = R(A_new) \\ b          # factorize A_new reusing the ordering, then solve
    F = R(A_new)               # just the numeric factorization

`method`:
- `:cholesky` / `:direct` (default) — SPD; `analyze` + `factorize`.
- `:ldlt` — symmetric indefinite; `analyze` + `ldlt`.
- `:lu` — unsymmetric; `lu_analyze` + `lu_factorize`.
- `:klu` — unsymmetric block-triangular form; `klu_analyze` + `klu_factorize`.
- `:qr` — QR/LQ; `qr_analyze` + `qr_factorize`.

Keyword arguments passed on construction (`ordering`, `perm`, `supernode_min`,
`relax`, `relax_fill`, `rtol`, `full`, `pivot`, …) are forwarded to the
symbolic phase; keyword arguments passed on each call (`check`, `tol`, `shift`,
`parallel`, `scale`, `method`, …) are forwarded to the numeric phase. An
explicit custom permutation `perm = p` (1-based `p[new] = old`) or
`ordering = p` / `:user` + `perm` is validated and stored in the analysis
(`Jabr.perm(R.analysis)`, `Jabr.colperm(R.analysis)`) and reused unchanged on
every `R(A_new)` refactorization; `:qr` keeps the resolved static column order
(or, for rank-revealing QR, the fixed initial order) across refactorizations.
`A_new` must have the *same sparsity pattern* and dimensions as `A` (the
standard `analyze`/`factorize` contract); only the values may differ. A
different pattern throws `ArgumentError` (`:cholesky`/`:ldlt` accept a pattern
covered by the analyzed symbolic factor; `:lu`, `:klu` and `:qr` require the
identical stored pattern, or a dense operand of the same size for a dense `A`).
"""
struct Refactorization{A}
    method::Symbol
    analysis::A
    # Stored CSC pattern of `A` for `:lu`/`:qr` (whose analyses keep only an
    # ordering): `nothing` for the other methods, empty `colptr` for a dense `A`.
    pattern::Union{Nothing,Tuple{Int,Int,Vector{Int},Vector{Int}}}
end
Refactorization(method::Symbol, analysis) = Refactorization(method, analysis, nothing)

const _SparseSymView = Union{
    SymmetricView{<:Any,<:SparseMatrixCSC},HermitianView{<:Any,<:SparseMatrixCSC}
}

# The stored pattern `(m, n, colptr, rowval)` of a sparse operand (copied), or
# `(m, n, Int[], Int[])` for a dense one (a dense `AbstractMatrix` or a
# dense-backed `SparseMatrixCSC`, whose zero entries are values, not pattern).
function _refactor_pattern(A::AbstractMatrix)
    S = A isa _SparseSymView ? _full_sparse(A) : A
    m, n = size(S)
    S isa SparseMatrixCSC && !S.dense && return (m, n, copy(S.colptr), copy(S.rowval))
    return (m, n, Int[], Int[])
end

function _check_refactor_pattern(R::Refactorization, A::AbstractMatrix)
    pat = R.pattern
    pat === nothing && return nothing
    m, n, cp, rv = pat
    size(A) == (m, n) || throw(
        DimensionMismatch(
            "Refactorization is for a $m×$n matrix; got $(size(A, 1))×$(size(A, 2))"
        ),
    )
    S = A isa _SparseSymView ? _full_sparse(A) : A
    same = if isempty(cp)
        !(S isa SparseMatrixCSC) || S.dense
    else
        S isa SparseMatrixCSC && !S.dense && S.colptr == cp && S.rowval == rv
    end
    same || throw(
        ArgumentError(
            "Refactorization: the matrix does not have the analyzed sparsity " *
            "pattern; build a new Refactorization after changing the pattern",
        ),
    )
    return nothing
end

function Refactorization(A::AbstractMatrix; method::Symbol=:cholesky, kwargs...)
    if method === :cholesky || method === :direct
        return Refactorization(:cholesky, analyze(A; kwargs...))
    elseif method === :ldlt
        return Refactorization(:ldlt, analyze(A; kwargs...))
    elseif method === :lu
        return Refactorization(:lu, lu_analyze(A; kwargs...), _refactor_pattern(A))
    elseif method === :klu
        return Refactorization(:klu, klu_analyze(A; kwargs...))
    elseif method === :qr
        return Refactorization(:qr, qr_analyze(A; kwargs...), _refactor_pattern(A))
    else
        throw(
            ArgumentError(
                "Refactorization: unknown method :$method (use :cholesky, :ldlt, :lu, :klu, or :qr)",
            ),
        )
    end
end

# Numeric re-factorization reusing the cached ordering.
function (R::Refactorization{<:CholeskyAnalysis})(A::AbstractMatrix; kwargs...)
    return if R.method === :ldlt
        ldlt(R.analysis, A; kwargs...)
    else
        factorize(R.analysis, A; kwargs...)
    end
end
function (R::Refactorization{<:LuAnalysis})(A::AbstractMatrix; kwargs...)
    _check_refactor_pattern(R, A)
    return lu_factorize(R.analysis, A; kwargs...)
end
function (R::Refactorization{<:KluAnalysis})(A::AbstractMatrix; kwargs...)
    return klu_factorize(R.analysis, A; kwargs...)
end
function (R::Refactorization{<:QrAnalysis})(A::AbstractMatrix; kwargs...)
    _check_refactor_pattern(R, A)
    return qr_factorize(R.analysis, A; kwargs...)
end
