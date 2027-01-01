# `Jabr.BLAS`: the complete BLAS (levels 1, 2 and 3) with the calling
# conventions of `LinearAlgebra.BLAS`, on Jabr's kernels.

"""
    Jabr.BLAS

BLAS levels 1, 2 and 3 with the signatures of `LinearAlgebra.BLAS` (character
options, `(n, x, incx)` strided forms, banded and packed storage), computed by
Jabr's kernels instead of an external BLAS. It also provides the routines
`LinearAlgebra.BLAS` does not wrap (`rotg`, `rotm!`, `rotmg`, `swap!`,
`gerc!`, `syr2!`, `her2!`, `hpr!`, `spr2!`, `hpr2!`, `tbmv!`, `tbsv!`,
`tpmv!`, `tpsv!`, `hbmv!`).

Backend: Zig matrices and vectors (`ZigColMajorMatrix`, `ZigRowMajorMatrix`,
`ZigVector`, their views and wrappers) run only the Zig kernels, and combine
only with each other: convert plain arrays explicitly. A call the Zig
kernels cannot take (mixed element types, non-strided views) throws. All
other arrays (`Matrix`, strided views, `Jabr.Julia` matrices, any element
type) run the pure-Julia kernels.
"""
module BLAS

using ..Jabr: Jabr, AbstractLayoutMatrix, JuliaBlas12, Zig

const _J12 = JuliaBlas12

export rot!,
    scal!,
    scal,
    blascopy!,
    dot,
    dotc,
    dotu,
    nrm2,
    asum,
    iamax,
    axpy!,
    axpby!,
    gemv!,
    gemv,
    gbmv!,
    gbmv,
    hemv!,
    hemv,
    hbmv!,
    hbmv,
    hpmv!,
    symv!,
    symv,
    sbmv!,
    sbmv,
    spmv!,
    trmv!,
    trmv,
    trsv!,
    trsv,
    ger!,
    geru!,
    gerc!,
    her!,
    hpr!,
    syr!,
    spr!,
    gemmt!,
    gemmt,
    gemm!,
    gemm,
    symm!,
    symm,
    hemm!,
    hemm,
    syrk!,
    syrk,
    herk!,
    herk,
    syr2k!,
    syr2k,
    her2k!,
    her2k,
    trmm!,
    trmm,
    trsm!,
    trsm

"""
    set_num_threads(n::Integer)

Set the default number of worker threads (`n ≥ 1`) for every Jabr call that
does not pass `threads` explicitly: the Level-3 functions of `Jabr.BLAS`, the
BLAS-3 sugar (`gemm!`, ...), and `*`, `\\`, `/`, `Jabr.mul!` & co. The
default is 1. The Julia kernels never use more than `Threads.nthreads()`
workers, and the Zig kernels never more than their worker pool's limit.
Levels 1 and 2 are single-threaded.
"""
function set_num_threads(n::Integer)
    n >= 1 || throw(ArgumentError("number of threads must be >= 1, got $n"))
    Jabr._DEFAULT_THREADS[] = Int(n)
    return nothing
end

"""
    get_num_threads() -> Int

Default number of worker threads set by [`set_num_threads`](@ref).
"""
get_num_threads() = Jabr._default_threads()

# Zig matrices and anything wrapping one (views, reshapes, `vec`, structured
# views): these run only the Zig kernels.
_has_zig(x) = Jabr._on_zig(x)
# Inlined recursion: `any` over a long heterogeneous tuple is not unrolled and
# boxes every argument.
@inline _any_zig() = false
@inline _any_zig(a, rest::Vararg{Any,N}) where {N} = _has_zig(a) || _any_zig(rest...)
@inline _zig_wanted(args::Vararg{Any,N}) where {N} = _any_zig(args...)

# ---------------------------------------------------------------------------
# Option parsing (LinearAlgebra.BLAS conventions)
# ---------------------------------------------------------------------------

function _chkuplo(uplo::AbstractChar)
    (uplo == 'U' || uplo == 'L') || throw(
        ArgumentError("uplo argument must be 'U' (upper) or 'L' (lower), got '$uplo'")
    )
    return uplo == 'U'
end
function _chktrans(t::AbstractChar)
    (t == 'N' || t == 'T' || t == 'C') || throw(
        ArgumentError(
            "trans argument must be 'N' (no transpose), 'T' (transpose), or 'C' (conjugate transpose), got '$t'",
        ),
    )
    return (t != 'N', t == 'C')
end
function _chkdiag(d::AbstractChar)
    (d == 'N' || d == 'U') ||
        throw(ArgumentError("diag argument must be 'U' (unit) or 'N' (non-unit), got '$d'"))
    return d == 'U'
end
function _chkside(s::AbstractChar)
    (s == 'L' || s == 'R') || throw(
        ArgumentError(
            "side argument must be 'L' (left hand multiply) or 'R' (right hand multiply), got '$s'",
        ),
    )
    return s == 'L'
end

# Strided `(n, X, incx)` view with BLAS semantics (a negative increment walks
# the buffer backwards from its end). A zero increment reads `X[1]` `n` times
# for a source operand; a destination (`dest=true`) with a zero increment and
# `n > 1` would alias itself and throws.
function _sv(X::AbstractArray, n::Integer, inc::Integer; dest::Bool=false)
    n = Int(n)
    inc = Int(inc)
    n < 0 && throw(ArgumentError("n must be non-negative"))
    v = vec(X)
    n == 0 && return view(v, 1:0)
    if inc == 0
        dest && n > 1 && _zs_dest()
        isempty(v) && throw(BoundsError(X, 1))
        return view(v, StepRangeLen(1, 0, n))
    end
    span = (n - 1) * abs(inc) + 1
    span <= length(v) || throw(BoundsError(X, span))
    return inc > 0 ? view(v, 1:inc:span) : view(v, span:inc:1)
end

_vecarg(x::AbstractVector) = x
_vecarg(x::AbstractArray) = vec(x)

# ---------------------------------------------------------------------------
# Level 1
# ---------------------------------------------------------------------------

"""
    scal!(n, a, X, incx) / scal!(a, X)

Overwrite `X` with `a * X` (the first `n` strided elements).
"""
function scal!(n::Integer, a::Number, X::AbstractArray, incx::Integer)
    return (_l1(Val(:scal!), a, _sv(X, n, incx; dest=true)); X)
end
scal!(a::Number, X::AbstractArray) = (_l1(Val(:scal!), a, _vecarg(X)); X)
"""
    scal(n, a, X, incx) / scal(a, X): `a * X` in a new array.
"""
scal(n::Integer, a::Number, X::AbstractArray, incx::Integer) = scal!(n, a, copy(X), incx)
scal(a::Number, X::AbstractArray) = scal!(a, copy(X))

"""
    blascopy!(n, X, incx, Y, incy)

Copy `n` strided elements of `X` into `Y`.
"""
function blascopy!(
    n::Integer, X::AbstractArray, incx::Integer, Y::AbstractArray, incy::Integer
)
    return (_l1(Val(:copy!), _sv(Y, n, incy; dest=true), _sv(X, n, incx)); Y)
end

"""
    swap!(n, X, incx, Y, incy) / swap!(X, Y): exchange the strided elements.
"""
function swap!(n::Integer, X::AbstractArray, incx::Integer, Y::AbstractArray, incy::Integer)
    return (
        _l1(Val(:swap!), _sv(X, n, incx; dest=true), _sv(Y, n, incy; dest=true)); (X, Y)
    )
end
swap!(X::AbstractVector, Y::AbstractVector) = (_l1(Val(:swap!), X, Y); (X, Y))

"""
    rot!(n, X, incx, Y, incy, c, s) / rot!(X, Y, c, s)

Apply the plane rotation `(x, y) ← (c*x + s*y, -conj(s)*x + c*y)`.
"""
function rot!(
    n::Integer,
    X::AbstractArray,
    incx::Integer,
    Y::AbstractArray,
    incy::Integer,
    c::Real,
    s::Number,
)
    return (
        _l1(Val(:rot!), _sv(X, n, incx; dest=true), _sv(Y, n, incy; dest=true), c, s);
        (X, Y)
    )
end
function rot!(X::AbstractVector, Y::AbstractVector, c::Real, s::Number)
    return (_l1(Val(:rot!), X, Y, c, s); (X, Y))
end

"""
    rotg(a, b) -> (c, s, r): plane rotation zeroing `b` (`xROTG`).
"""
rotg(a::Number, b::Number) = _J12.rotg(a, b)
"""
    rotmg(d1, d2, x1, y1) -> (d1, d2, x1, param): modified Givens (`xROTMG`).
"""
function rotmg(d1::Real, d2::Real, x1::Real, y1::Real)
    return _J12.rotmg(promote(float(d1), d2, x1, y1)...)
end
"""
    rotm!(n, X, incx, Y, incy, param) / rotm!(X, Y, param): apply a modified Givens rotation.
"""
function rotm!(
    n::Integer,
    X::AbstractArray,
    incx::Integer,
    Y::AbstractArray,
    incy::Integer,
    param::AbstractVector,
)
    return (
        _J12.rotm!(_sv(X, n, incx; dest=true), _sv(Y, n, incy; dest=true), param); (X, Y)
    )
end
function rotm!(X::AbstractVector, Y::AbstractVector, param::AbstractVector)
    return (_J12.rotm!(X, Y, param); (X, Y))
end

"""
    dot(n, X, incx, Y, incy) / dot(x, y)

`Σ x[i] * y[i]` for real vectors (`dotc` for complex ones).
"""
function dot(n::Integer, X::AbstractArray, incx::Integer, Y::AbstractArray, incy::Integer)
    return dotc(n, X, incx, Y, incy)
end
dot(x::AbstractArray, y::AbstractArray) = dotc(x, y)
"""
    dotc(n, X, incx, Y, incy) / dotc(x, y): `Σ conj(x[i]) * y[i]`.
"""
function dotc(n::Integer, X::AbstractArray, incx::Integer, Y::AbstractArray, incy::Integer)
    return _l1(Val(:dotc), _sv(X, n, incx), _sv(Y, n, incy))
end
dotc(x::AbstractArray, y::AbstractArray) = _l1(Val(:dotc), _vecarg(x), _vecarg(y))
"""
    dotu(n, X, incx, Y, incy) / dotu(x, y): `Σ x[i] * y[i]`.
"""
function dotu(n::Integer, X::AbstractArray, incx::Integer, Y::AbstractArray, incy::Integer)
    return _l1(Val(:dotu), _sv(X, n, incx), _sv(Y, n, incy))
end
dotu(x::AbstractArray, y::AbstractArray) = _l1(Val(:dotu), _vecarg(x), _vecarg(y))

"""
    nrm2(n, X, incx) / nrm2(x): Euclidean norm (scaled, overflow-safe).
"""
nrm2(n::Integer, X::AbstractArray, incx::Integer) = _l1(Val(:nrm2), _sv(X, n, incx))
nrm2(x::AbstractArray) = _l1(Val(:nrm2), _vecarg(x))
"""
    asum(n, X, incx) / asum(x): `Σ |real(x[i])| + |imag(x[i])|`.
"""
asum(n::Integer, X::AbstractArray, incx::Integer) = _l1(Val(:asum), _sv(X, n, incx))
asum(x::AbstractArray) = _l1(Val(:asum), _vecarg(x))
"""
    iamax(n, dx, incx) / iamax(dx): index of the first maximal `|re| + |im|` (0 if empty).
"""
iamax(n::Integer, dx::AbstractArray, incx::Integer) = _l1(Val(:iamax), _sv(dx, n, incx))
iamax(dx::AbstractArray) = _l1(Val(:iamax), _vecarg(dx))

"""
    axpy!(a, X, Y) / axpy!(a, X, rx, Y, ry) / axpy!(n, a, X, incx, Y, incy)

`Y = a * X + Y` (whole arrays, index ranges, or `n` strided elements).
"""
function axpy!(a::Number, X::AbstractArray, Y::AbstractArray)
    length(X) == length(Y) ||
        throw(DimensionMismatch("x has length $(length(X)), but y has length $(length(Y))"))
    _l1(Val(:axpy!), a, _vecarg(X), _vecarg(Y))
    return Y
end
function axpy!(
    a::Number,
    X::AbstractArray,
    rx::AbstractRange{<:Integer},
    Y::AbstractArray,
    ry::AbstractRange{<:Integer},
)
    length(rx) == length(ry) || throw(DimensionMismatch("ranges of differing lengths"))
    _chkrange(X, rx)
    _chkrange(Y, ry)
    _l1(Val(:axpy!), a, view(vec(X), rx), view(vec(Y), ry))
    return Y
end

function _chkrange(X, r)
    isempty(r) && return nothing
    (minimum(r) >= 1 && maximum(r) <= length(X)) ||
        throw(ArgumentError("range $r out of bounds for an array of length $(length(X))"))
    return nothing
end

"""
    Jabr.BLAS.copyto!(dest, rdest, src, rsrc) -> dest

Copy `src[rsrc]` to `dest[rdest]` (equal-length ranges), like
`LinearAlgebra.BLAS.copyto!`. Not exported (it would shadow `Base.copyto!`).
"""
function copyto!(
    dest::AbstractArray,
    rdest::AbstractRange{<:Integer},
    src::AbstractArray,
    rsrc::AbstractRange{<:Integer},
)
    length(rdest) == length(rsrc) ||
        throw(DimensionMismatch("ranges must be of the same length"))
    _chkrange(dest, rdest)
    _chkrange(src, rsrc)
    _l1(Val(:copy!), view(vec(dest), rdest), view(vec(src), rsrc))
    return dest
end
copyto!(args...) = Base.copyto!(args...)
function axpy!(
    n::Integer, a::Number, X::AbstractArray, incx::Integer, Y::AbstractArray, incy::Integer
)
    return (_l1(Val(:axpy!), a, _sv(X, n, incx), _sv(Y, n, incy; dest=true)); Y)
end
"""
    axpby!(a, X, b, Y): `Y = a * X + b * Y`.
"""
function axpby!(a::Number, X::AbstractArray, b::Number, Y::AbstractArray)
    length(X) == length(Y) ||
        throw(DimensionMismatch("x has length $(length(X)), but y has length $(length(Y))"))
    _l1(Val(:axpby!), a, _vecarg(X), b, _vecarg(Y))
    return Y
end

# A destination with stride 0 aliases itself: every update would race.
_zerostride(x) = x isa StridedVector && length(x) > 1 && stride(x, 1) == 0
function _zerostride(x::Zig._LayoutVecView)
    return length(x) > 1 && step(only(parentindices(x))) == 0
end
@noinline _zs_dest() = throw(ArgumentError("dest vector with 0 stride is not allowed"))
const _L1_DEST = ((scal!)=2, (copy!)=1, (swap!)=0, (rot!)=0, (axpy!)=3, (axpby!)=4)

# Level-1 dispatcher: Zig for supported strided vectors when requested.
function _l1(::Val{op}, args::Vararg{Any,N}) where {op,N}
    d = get(_L1_DEST, op, -1)
    if d > 0
        _zerostride(args[d]) && _zs_dest()
    elseif d == 0
        (_zerostride(args[1]) || _zerostride(args[2])) && _zs_dest()
    end
    Jabr._check_zig_args(args...)
    if _any_zig(args...)
        r = Zig._blas1(Val(op), args...)
        r === Zig._NOZIG || return r
        # Zig matrices run only the Zig kernels.
        Zig._no_kernel(string(op), args...)
    end
    return _l1_julia(Val(op), args...)
end
function _l1_julia(::Val{op}, args::Vararg{Any,N}) where {op,N}
    if op === :scal!
        _J12.scal!(args...)
    elseif op === :copy!
        _J12.copy!(args...)
    elseif op === :swap!
        _J12.swap!(args...)
    elseif op === :rot!
        _J12.rot!(args...)
    elseif op === :dotc
        _J12.dotc(args...)
    elseif op === :dotu
        _J12.dotu(args...)
    elseif op === :nrm2
        _J12.nrm2(args...)
    elseif op === :asum
        _J12.asum(args...)
    elseif op === :iamax
        _J12.iamax(args...)
    elseif op === :axpy!
        _J12.axpy!(args...)
    elseif op === :axpby!
        _J12.axpby!(args...)
    else
        throw(ArgumentError("unknown level-1 op $op"))
    end
end

# ---------------------------------------------------------------------------
# Level 2
# ---------------------------------------------------------------------------

# Level-2 dispatcher: `kind` names the operation; Zig handles supported
# element types on strided storage, everything else runs in Julia.
function _l2(::Val{kind}, args::Vararg{Any,N}) where {kind,N}
    # gemv/symv write `y` (first argument); tri writes `x` (7th).
    dst = if kind === :gemv || kind === :symv
        args[1]
    elseif kind === :tri
        args[7]
    else
        nothing
    end
    dst !== nothing && _zerostride(dst) && _zs_dest()
    Jabr._check_zig_args(args...)
    if _any_zig(args...)
        r = Zig._blas2(Val(kind), args...)
        r === Zig._NOZIG || return r
        Zig._no_kernel(string(kind), args...)
    end
    return _l2_julia(Val(kind), args...)
end

# Zig matrices (dense or packed): the Zig kernels, or an error.
function _l2_zig(::Val{kind}, args::Vararg{Any,N}) where {kind,N}
    r = Zig._blas2(Val(kind), args...)
    r === Zig._NOZIG || return r
    return Zig._no_kernel(string(kind), args...)
end

function _l2_julia(::Val{kind}, args::Vararg{Any,N}) where {kind,N}
    if kind === :gemv
        y, A, m, n, x, a, b, tr, cj, kl, ku = args
        S = kl < 0 ? _J12._Dense(A) : _J12._Band(A, kl, ku)
        return _J12.gemv!(y, S, m, n, x, a, b, tr, cj)
    elseif kind === :symv
        y, A, n, upper, herm, x, a, b, k, packed, cja = args
        S = if packed
            _J12._Packed(A, n, upper)
        elseif k < 0
            _J12._Dense(A)
        else
            (upper ? _J12._Band(A, 0, k) : _J12._Band(A, k, 0))
        end
        return _J12.symv!(y, S, n, upper, herm, x, a, b, cja)
    elseif kind === :tri
        A, n, upper, tr, cj, unit, x, k, packed, solve = args
        S = if packed
            _J12._Packed(A, n, upper)
        elseif k < 0
            _J12._Dense(A)
        else
            (upper ? _J12._Band(A, 0, k) : _J12._Band(A, k, 0))
        end
        return if solve
            _J12.trsv!(S, n, upper, tr, cj, unit, x)
        else
            _J12.trmv!(S, n, upper, tr, cj, unit, x)
        end
    elseif kind === :ger
        A, m, n, x, y, a, cjy = args
        _J12.ger!(_J12._Dense(A), m, n, x, y, a, cjy)
        return A
    elseif kind === :syr
        A, n, upper, herm, x, a, packed = args
        S = packed ? _J12._Packed(A, n, upper) : _J12._Dense(A)
        _J12.syr!(S, n, upper, herm, x, a)
        return A
    elseif kind === :syr2
        A, n, upper, herm, x, y, a, packed = args
        S = packed ? _J12._Packed(A, n, upper) : _J12._Dense(A)
        _J12.syr2!(S, n, upper, herm, x, y, a)
        return A
    end
    return throw(ArgumentError("unknown level-2 op $kind"))
end

_promote_scalar(::Type{T}, a) where {T} = convert(T, a)

function _checksquare(A)
    m, n = size(A)
    m == n || throw(DimensionMismatch("matrix is not square: dimensions are $(size(A))"))
    return n
end

"""
    gemv!(tA, alpha, A, x, beta, y)

`y = alpha * op(A) * x + beta * y` with `op` from `tA` (`'N'`, `'T'`, `'C'`).
"""
function gemv!(
    trans::AbstractChar,
    alpha::Number,
    A::AbstractVecOrMat,
    X::AbstractVector,
    beta::Number,
    Y::AbstractVector,
)
    tr, cj = _chktrans(trans)
    m, n = size(A, 1), size(A, 2)
    lx = tr ? m : n
    ly = tr ? n : m
    length(X) == lx ||
        throw(DimensionMismatch("A has dimensions $(size(A)), X has length $(length(X))"))
    length(Y) == ly ||
        throw(DimensionMismatch("A has dimensions $(size(A)), Y has length $(length(Y))"))
    T = eltype(Y)
    _l2(
        Val(:gemv),
        Y,
        A isa AbstractVector ? reshape(A, :, 1) : A,
        m,
        n,
        X,
        T(alpha),
        T(beta),
        tr,
        cj,
        -1,
        -1,
    )
    return Y
end
"""
    gemv(tA, alpha, A, x) / gemv(tA, A, x): `alpha * op(A) * x` in a new vector.
"""
function gemv(trans::AbstractChar, alpha::Number, A::AbstractMatrix, X::AbstractVector)
    tr, _ = _chktrans(trans)
    T = _restype(alpha, A, X)
    Y = Jabr._zeros_vector(T, tr ? size(A, 2) : size(A, 1), A, X)
    return gemv!(trans, alpha, A, X, zero(T), Y)
end
function gemv(trans::AbstractChar, A::AbstractMatrix, X::AbstractVector)
    return gemv(trans, one(eltype(A)), A, X)
end

"""
    gbmv!(trans, m, kl, ku, alpha, A, x, beta, y)

`y = alpha * op(A) * x + beta * y` for the `m × size(A, 2)` band matrix with
`kl` sub- and `ku` super-diagonals in BLAS band storage `A`.
"""
function gbmv!(
    trans::AbstractChar,
    m::Integer,
    kl::Integer,
    ku::Integer,
    alpha::Number,
    A::AbstractMatrix,
    x::AbstractVector,
    beta::Number,
    y::AbstractVector,
)
    tr, cj = _chktrans(trans)
    n = size(A, 2)
    size(A, 1) >= kl + ku + 1 || throw(
        DimensionMismatch(
            "band storage has $(size(A, 1)) rows; need kl + ku + 1 = $(kl + ku + 1)"
        ),
    )
    length(x) == (tr ? m : n) || throw(DimensionMismatch("x has length $(length(x))"))
    length(y) == (tr ? n : m) || throw(DimensionMismatch("y has length $(length(y))"))
    T = eltype(y)
    _l2(Val(:gemv), y, A, Int(m), n, x, T(alpha), T(beta), tr, cj, Int(kl), Int(ku))
    return y
end
"""
    gbmv(trans, m, kl, ku, alpha, A, x) / gbmv(trans, m, kl, ku, A, x)
"""
function gbmv(
    trans::AbstractChar,
    m::Integer,
    kl::Integer,
    ku::Integer,
    alpha::Number,
    A::AbstractMatrix,
    x::AbstractVector,
)
    tr, _ = _chktrans(trans)
    T = _restype(alpha, A, x)
    y = Jabr._zeros_vector(T, tr ? size(A, 2) : m, A, x)
    return gbmv!(trans, m, kl, ku, alpha, A, x, zero(T), y)
end
function gbmv(
    trans::AbstractChar,
    m::Integer,
    kl::Integer,
    ku::Integer,
    A::AbstractMatrix,
    x::AbstractVector,
)
    return gbmv(trans, m, kl, ku, one(eltype(A)), A, x)
end

for (f, herm) in ((:symv, false), (:hemv, true))
    fb = Symbol(f, :!)
    @eval begin
        """
            $($(string(fb)))(ul, alpha, A, x, beta, y)

        `y = alpha * A * x + beta * y` with $($(herm ? "Hermitian" : "symmetric")) `A`
        read from triangle `ul` (`'U'`/`'L'`).
        """
        function $fb(
            uplo::AbstractChar,
            alpha::Number,
            A::AbstractMatrix,
            x::AbstractVector,
            beta::Number,
            y::AbstractVector,
        )
            upper = _chkuplo(uplo)
            n = _checksquare(A)
            length(x) == n || throw(
                DimensionMismatch("A has size $(size(A)), and x has length $(length(x))"),
            )
            length(y) == n || throw(
                DimensionMismatch("A has size $(size(A)), and y has length $(length(y))"),
            )
            T = eltype(y)
            _l2(Val(:symv), y, A, n, upper, $herm, x, T(alpha), T(beta), -1, false, false)
            return y
        end
        """
            $($(string(f)))(ul, alpha, A, x) / $($(string(f)))(ul, A, x)
        """
        function $f(uplo::AbstractChar, alpha::Number, A::AbstractMatrix, x::AbstractVector)
            T = _restype(alpha, A, x)
            return $fb(uplo, alpha, A, x, zero(T), Jabr._zeros_vector(T, size(A, 1), A, x))
        end
        $f(uplo::AbstractChar, A::AbstractMatrix, x::AbstractVector) =
            $f(uplo, one(eltype(A)), A, x)
    end
end

for (f, herm) in ((:sbmv, false), (:hbmv, true))
    fb = Symbol(f, :!)
    @eval begin
        """
            $($(string(fb)))(uplo, k, alpha, A, x, beta, y)

        `y = alpha * A * x + beta * y` with $($(herm ? "Hermitian" : "symmetric")) band
        `A` (`k` off-diagonals, triangle `uplo`, BLAS band storage).
        """
        function $fb(
            uplo::AbstractChar,
            k::Integer,
            alpha::Number,
            A::AbstractMatrix,
            x::AbstractVector,
            beta::Number,
            y::AbstractVector,
        )
            upper = _chkuplo(uplo)
            n = size(A, 2)
            size(A, 1) >= k + 1 || throw(
                DimensionMismatch(
                    "band storage has $(size(A, 1)) rows; need k + 1 = $(k + 1)"
                ),
            )
            length(x) == n || throw(
                DimensionMismatch("A has size $(size(A)), and x has length $(length(x))"),
            )
            length(y) == n || throw(
                DimensionMismatch("A has size $(size(A)), and y has length $(length(y))"),
            )
            T = eltype(y)
            _l2(
                Val(:symv),
                y,
                A,
                n,
                upper,
                $herm,
                x,
                T(alpha),
                T(beta),
                Int(k),
                false,
                false,
            )
            return y
        end
        """
            $($(string(f)))(uplo, k, alpha, A, x) / $($(string(f)))(uplo, k, A, x)

        Allocating form of [`$($(string(fb)))`](@ref): returns `alpha * A * x`.
        """
        function $f(
            uplo::AbstractChar,
            k::Integer,
            alpha::Number,
            A::AbstractMatrix,
            x::AbstractVector,
        )
            T = _restype(alpha, A, x)
            return $fb(
                uplo, k, alpha, A, x, zero(T), Jabr._zeros_vector(T, size(A, 2), A, x)
            )
        end
        $f(uplo::AbstractChar, k::Integer, A::AbstractMatrix, x::AbstractVector) =
            $f(uplo, k, one(eltype(A)), A, x)
    end
end

function _packed_n(AP::AbstractVector, n::Integer)
    length(AP) >= (n * (n + 1)) >> 1 || throw(
        DimensionMismatch(
            "packed storage has length $(length(AP)); need n(n+1)/2 = $((n * (n + 1)) >> 1)",
        ),
    )
    return Int(n)
end

for (f, herm) in ((:spmv!, false), (:hpmv!, true))
    @eval begin
        """
            $($(string(f)))(uplo, alpha, AP, x, beta, y)

        `y = alpha * A * x + beta * y` with $($(herm ? "Hermitian" : "symmetric")) `A` in
        packed storage `AP` (triangle `uplo`, column-major order).
        """
        function $f(
            uplo::AbstractChar,
            alpha::Number,
            AP::AbstractArray,
            x::AbstractArray,
            beta::Number,
            y::AbstractArray,
        )
            upper = _chkuplo(uplo)
            n = length(y)
            length(x) == n ||
                throw(DimensionMismatch("x has length $(length(x)), but y has length $n"))
            _packed_n(_vecarg(AP), n)
            T = eltype(y)
            _l2(
                Val(:symv),
                _vecarg(y),
                _vecarg(AP),
                n,
                upper,
                $herm,
                _vecarg(x),
                T(alpha),
                T(beta),
                -1,
                true,
                false,
            )
            return y
        end
    end
end

"""
    trmv!(ul, tA, dA, A, b): `b = op(A) * b` for triangular `A`.
"""
function trmv!(
    uplo::AbstractChar,
    trans::AbstractChar,
    diag::AbstractChar,
    A::AbstractMatrix,
    x::AbstractVector,
)
    upper = _chkuplo(uplo)
    tr, cj = _chktrans(trans)
    unit = _chkdiag(diag)
    n = _checksquare(A)
    length(x) == n ||
        throw(DimensionMismatch("A has size ($n,$n), x has length $(length(x))"))
    _l2(Val(:tri), A, n, upper, tr, cj, unit, x, -1, false, false)
    return x
end
"""
    trmv(ul, tA, dA, A, b): `op(A) * b` in a new vector.
"""
function trmv(
    uplo::AbstractChar,
    trans::AbstractChar,
    diag::AbstractChar,
    A::AbstractMatrix,
    x::AbstractVector,
)
    return trmv!(uplo, trans, diag, A, copyto!(similar(x, _restype(true, A, x)), x))
end
"""
    trsv!(ul, tA, dA, A, b): solve `op(A) * x = b` in place.
"""
function trsv!(
    uplo::AbstractChar,
    trans::AbstractChar,
    diag::AbstractChar,
    A::AbstractMatrix,
    x::AbstractVector,
)
    upper = _chkuplo(uplo)
    tr, cj = _chktrans(trans)
    unit = _chkdiag(diag)
    n = _checksquare(A)
    length(x) == n ||
        throw(DimensionMismatch("size of A is $n != length(x) = $(length(x))"))
    _l2(Val(:tri), A, n, upper, tr, cj, unit, x, -1, false, true)
    return x
end
"""
    trsv(ul, tA, dA, A, b): the solution of `op(A) * x = b` in a new vector.
"""
function trsv(
    uplo::AbstractChar,
    trans::AbstractChar,
    diag::AbstractChar,
    A::AbstractMatrix,
    x::AbstractVector,
)
    return trsv!(uplo, trans, diag, A, copyto!(similar(x, _restype(true, A, x)), x))
end

for (f, solve) in ((:tbmv!, false), (:tbsv!, true))
    @eval begin
        """
            $($(string(f)))(uplo, trans, diag, k, A, x)

        $($(solve ? "Solve `op(A) * x = b` in place" : "`x = op(A) * x`")) for triangular band `A`
        (`k` off-diagonals, BLAS band storage).
        """
        function $f(
            uplo::AbstractChar,
            trans::AbstractChar,
            diag::AbstractChar,
            k::Integer,
            A::AbstractMatrix,
            x::AbstractVector,
        )
            upper = _chkuplo(uplo)
            tr, cj = _chktrans(trans)
            unit = _chkdiag(diag)
            n = size(A, 2)
            size(A, 1) >= k + 1 ||
                throw(DimensionMismatch("band storage has $(size(A, 1)) rows; need k + 1"))
            length(x) == n ||
                throw(DimensionMismatch("A has $n columns, x has length $(length(x))"))
            _l2(Val(:tri), A, n, upper, tr, cj, unit, x, Int(k), false, $solve)
            return x
        end
    end
end
for (f, solve) in ((:tpmv!, false), (:tpsv!, true))
    @eval begin
        """
            $($(string(f)))(uplo, trans, diag, AP, x)

        $($(solve ? "Solve `op(A) * x = b` in place" : "`x = op(A) * x`")) for triangular `A`
        in packed storage `AP`.
        """
        function $f(
            uplo::AbstractChar,
            trans::AbstractChar,
            diag::AbstractChar,
            AP::AbstractArray,
            x::AbstractVector,
        )
            upper = _chkuplo(uplo)
            tr, cj = _chktrans(trans)
            unit = _chkdiag(diag)
            n = _packed_n(_vecarg(AP), length(x))
            _l2(Val(:tri), _vecarg(AP), n, upper, tr, cj, unit, x, -1, true, $solve)
            return x
        end
    end
end

function _ger(A, x, y, alpha, cjy)
    m, n = size(A)
    length(x) == m ||
        throw(DimensionMismatch("A has size ($m,$n), x has length $(length(x))"))
    length(y) == n ||
        throw(DimensionMismatch("A has size ($m,$n), y has length $(length(y))"))
    _l2(Val(:ger), A, m, n, x, y, eltype(A)(alpha), cjy)
    return A
end
"""
    ger!(alpha, x, y, A): `A = alpha * x * y' + A` (conjugating `y` for complex).
"""
function ger!(alpha::Number, x::AbstractVector, y::AbstractVector, A::AbstractMatrix)
    return _ger(A, x, y, alpha, eltype(A) <: Complex)
end
"""
    geru!(alpha, x, y, A): `A = alpha * x * transpose(y) + A`.
"""
function geru!(alpha::Number, x::AbstractVector, y::AbstractVector, A::AbstractMatrix)
    return _ger(A, x, y, alpha, false)
end
"""
    gerc!(alpha, x, y, A): `A = alpha * x * y' + A`.
"""
function gerc!(alpha::Number, x::AbstractVector, y::AbstractVector, A::AbstractMatrix)
    return _ger(A, x, y, alpha, true)
end

for (f, herm, packed) in
    ((:syr!, false, false), (:her!, true, false), (:spr!, false, true), (:hpr!, true, true))
    @eval begin
        """
            $($(string(f)))(uplo, alpha, x, A)

        Rank-1 update `A = alpha * x * $($(herm ? "x'" : "transpose(x)")) + A` of the
        $($(herm ? "Hermitian (real `alpha`)" : "symmetric")) `A` in triangle `uplo`$($(packed ? " (packed storage)" : "")).
        """
        function $f(uplo::AbstractChar, alpha::Number, x::AbstractArray, A::AbstractArray)
            upper = _chkuplo(uplo)
            xv = _vecarg(x)
            $(
                if packed
                    :(n = _packed_n(_vecarg(A), length(xv)))
                else
                    :(n = _checksquare(A);
                    length(xv) == n || throw(
                        DimensionMismatch("A has size ($n,$n), x has length $(length(xv))"),
                    ))
                end
            )
            $(
                if herm
                    :(isreal(alpha) || throw(DomainError(alpha, "alpha must be real")))
                else
                    nothing
                end
            )
            T = eltype(A)
            a = $(herm ? :(T(real(alpha))) : :(T(alpha)))
            _l2(Val(:syr), $(packed ? :(_vecarg(A)) : :A), n, upper, $herm, xv, a, $packed)
            return A
        end
    end
end

for (f, herm, packed) in (
    (:syr2!, false, false),
    (:her2!, true, false),
    (:spr2!, false, true),
    (:hpr2!, true, true),
)
    @eval begin
        """
            $($(string(f)))(uplo, alpha, x, y, A)

        Rank-2 update of the $($(herm ? "Hermitian" : "symmetric")) `A` in triangle `uplo`$($(packed ? " (packed storage)" : "")):
        $($(herm ? "`A = alpha*x*y' + conj(alpha)*y*x' + A`" : "`A = alpha*x*transpose(y) + alpha*y*transpose(x) + A`")).
        """
        function $f(
            uplo::AbstractChar,
            alpha::Number,
            x::AbstractArray,
            y::AbstractArray,
            A::AbstractArray,
        )
            upper = _chkuplo(uplo)
            xv = _vecarg(x)
            yv = _vecarg(y)
            length(yv) == length(xv) || throw(DimensionMismatch("x and y lengths differ"))
            $(
                if packed
                    :(n = _packed_n(_vecarg(A), length(xv)))
                else
                    :(n = _checksquare(A);
                    length(xv) == n || throw(
                        DimensionMismatch("A has size ($n,$n), x has length $(length(xv))"),
                    ))
                end
            )
            _l2(
                Val(:syr2),
                $(packed ? :(_vecarg(A)) : :A),
                n,
                upper,
                $herm,
                xv,
                yv,
                eltype(A)(alpha),
                $packed,
            )
            return A
        end
    end
end

# ---------------------------------------------------------------------------
# Level 3 (through the layout kernels; generic fallback for other arrays)
# ---------------------------------------------------------------------------

# Workspace for the call: Zig for Zig arguments (all of them, checked), else
# `nothing` (the Julia kernels).
function _ws3(::Type{T}, args...) where {T}
    Jabr._check_zig_args(args...)
    # Zig matrices run only the Zig kernels: a Zig workspace, or an error.
    _any_zig(args...) && return _ws3_zig(T, args...)
    return nothing
end

@noinline function _ws3_zig(::Type{T}, args...) where {T}
    Zig._abi_supported(T) || Zig._no_kernel("level-3", args...)
    Zig._load()
    Zig._compiled(T) || Zig._not_compiled(T)
    return Jabr._cached_ws(Zig.Workspace, T, 1)
end

_opchar(t::AbstractChar) = (_chktrans(t); Char(t))

"""
    gemm!(tA, tB, alpha, A, B, beta, C): `C = alpha * op(A) * op(B) + beta * C`.
"""
function gemm!(
    transA::AbstractChar,
    transB::AbstractChar,
    alpha::Number,
    A::AbstractVecOrMat,
    B::AbstractVecOrMat,
    beta::Number,
    C::AbstractVecOrMat,
)
    ta, ca = _chktrans(transA)
    tb, cb = _chktrans(transB)
    Am = A isa AbstractVector ? reshape(A, :, 1) : A
    Bm = B isa AbstractVector ? reshape(B, :, 1) : B
    Cm = C isa AbstractVector ? reshape(C, :, 1) : C
    m = ta ? size(Am, 2) : size(Am, 1)
    ka = ta ? size(Am, 1) : size(Am, 2)
    kb = tb ? size(Bm, 2) : size(Bm, 1)
    n = tb ? size(Bm, 1) : size(Bm, 2)
    (ka == kb && size(Cm) == (m, n)) || throw(
        DimensionMismatch(
            "A has size $(size(A)), B has size $(size(B)), C has size $(size(C))"
        ),
    )
    T = eltype(C)
    Jabr.gemm!(
        Cm, _opview(Am, ta, ca), _opview(Bm, tb, cb), T(alpha), T(beta); ws=_ws3(T, A, B, C)
    )
    return C
end
"""
    gemm(tA, tB, alpha, A, B) / gemm(tA, tB, A, B): `alpha * op(A) * op(B)` in a new matrix.
"""
function gemm(
    transA::AbstractChar,
    transB::AbstractChar,
    alpha::Number,
    A::AbstractVecOrMat,
    B::AbstractVecOrMat,
)
    ta, _ = _chktrans(transA)
    tb, _ = _chktrans(transB)
    T = _restype(alpha, A, B)
    m = ta ? size(A, 2) : size(A, 1)
    n = tb ? size(B, 1) : size(B, 2)
    return gemm!(transA, transB, alpha, A, B, zero(T), Jabr._zeros_matrix(T, m, n, A, B))
end
function gemm(
    transA::AbstractChar, transB::AbstractChar, A::AbstractVecOrMat, B::AbstractVecOrMat
)
    return gemm(transA, transB, one(promote_type(eltype(A), eltype(B))), A, B)
end

# Element type of a new result for the array arguments `xs` and scalar
# `alpha`: Zig arrays (one element type, checked) fix it, and the scalar is
# converted to it; plain arrays promote.
function _restype(alpha, xs::Vararg{AbstractArray,N}) where {N}
    Jabr._check_zig_args(xs...)
    Jabr._any_on_zig(xs...) && return eltype(first(xs))
    return promote_type(map(eltype, xs)..., typeof(alpha))
end

# op(X) as a zero-copy wrapper understood by the sugar normalization.
function _opview(X::AbstractMatrix, tr::Bool, cj::Bool)
    tr || return cj ? Jabr.conjview(X) : X
    r = Jabr._operand(X)
    if r !== nothing
        M = Jabr._flipview(r[1])
        return xor(r[2], cj) ? Jabr.conjview(M) : M
    end
    # Not representable as a layout matrix: materialize op(X).
    Y = Matrix{eltype(X)}(undef, size(X, 2), size(X, 1))
    @inbounds for j in axes(X, 2), i in axes(X, 1)
        Y[j, i] = cj ? conj(X[i, j]) : X[i, j]
    end
    return Y
end

"""
    gemmt!(uplo, tA, tB, alpha, A, B, beta, C)

Triangle `uplo` of `C = alpha * op(A) * op(B) + beta * C` (the other triangle
is not referenced).
"""
function gemmt!(
    uplo::AbstractChar,
    transA::AbstractChar,
    transB::AbstractChar,
    alpha::Number,
    A::AbstractVecOrMat,
    B::AbstractVecOrMat,
    beta::Number,
    C::AbstractVecOrMat,
)
    upper = _chkuplo(uplo)
    ta, ca = _chktrans(transA)
    tb, cb = _chktrans(transB)
    Am = A isa AbstractVector ? reshape(A, :, 1) : A
    Bm = B isa AbstractVector ? reshape(B, :, 1) : B
    m = ta ? size(Am, 2) : size(Am, 1)
    ka = ta ? size(Am, 1) : size(Am, 2)
    kb = tb ? size(Bm, 2) : size(Bm, 1)
    n = tb ? size(Bm, 1) : size(Bm, 2)
    (ka == kb && size(C) == (m, n) && m == n) || throw(
        DimensionMismatch(
            "A has size $(size(A)), B has size $(size(B)), C has size $(size(C))"
        ),
    )
    T = eltype(C)
    Jabr._gemmt_impl!(
        C,
        _opview(Am, ta, ca),
        _opview(Bm, tb, cb),
        T(alpha),
        T(beta),
        upper,
        _ws3(T, A, B, C),
    )
    return C
end
"""
    gemmt(uplo, tA, tB, alpha, A, B) / gemmt(uplo, tA, tB, A, B)
"""
function gemmt(
    uplo::AbstractChar,
    transA::AbstractChar,
    transB::AbstractChar,
    alpha::Number,
    A::AbstractVecOrMat,
    B::AbstractVecOrMat,
)
    ta, _ = _chktrans(transA)
    T = _restype(alpha, A, B)
    m = ta ? size(A, 2) : size(A, 1)
    return gemmt!(
        uplo, transA, transB, alpha, A, B, zero(T), Jabr._zeros_matrix(T, m, m, A, B)
    )
end
function gemmt(
    uplo::AbstractChar,
    transA::AbstractChar,
    transB::AbstractChar,
    A::AbstractVecOrMat,
    B::AbstractVecOrMat,
)
    return gemmt(uplo, transA, transB, one(promote_type(eltype(A), eltype(B))), A, B)
end

for (f, herm) in ((:symm, false), (:hemm, true))
    fb = Symbol(f, :!)
    @eval begin
        """
            $($(string(fb)))(side, ul, alpha, A, B, beta, C)

        `C = alpha*A*B + beta*C` (`side = 'L'`) or `alpha*B*A + beta*C` (`'R'`) with
        $($(herm ? "Hermitian" : "symmetric")) `A` read from triangle `ul`.
        """
        function $fb(
            side::AbstractChar,
            uplo::AbstractChar,
            alpha::Number,
            A::AbstractMatrix,
            B::AbstractMatrix,
            beta::Number,
            C::AbstractMatrix,
        )
            left = _chkside(side)
            upper = _chkuplo(uplo)
            m, n = size(C)
            j = _checksquare(A)
            j == (left ? m : n) ||
                throw(DimensionMismatch("A has size $(size(A)), C has size ($m,$n)"))
            size(B) == (m, n) ||
                throw(DimensionMismatch("B has size $(size(B)), C has size ($m,$n)"))
            T = eltype(C)
            Jabr.$fb(
                C,
                A,
                B,
                T(alpha),
                T(beta);
                side=left ? :L : :R,
                uplo=upper ? :U : :L,
                ws=_ws3(T, A, B, C),
            )
            return C
        end
        """
            $($(string(f)))(side, ul, alpha, A, B) / $($(string(f)))(side, ul, A, B)
        """
        function $f(
            side::AbstractChar,
            uplo::AbstractChar,
            alpha::Number,
            A::AbstractMatrix,
            B::AbstractMatrix,
        )
            T = _restype(alpha, A, B)
            return $fb(
                side,
                uplo,
                alpha,
                A,
                B,
                zero(T),
                Jabr._zeros_matrix(T, size(B, 1), size(B, 2), A, B),
            )
        end
        $f(side::AbstractChar, uplo::AbstractChar, A::AbstractMatrix, B::AbstractMatrix) =
            $f(side, uplo, one(eltype(A)), A, B)
    end
end

"""
    syrk!(uplo, trans, alpha, A, beta, C)

Triangle `uplo` of `C = alpha * A * transpose(A) + beta * C` (`trans = 'N'`)
or `alpha * transpose(A) * A + beta * C` (`'T'`).
"""
function syrk!(
    uplo::AbstractChar,
    trans::AbstractChar,
    alpha::Number,
    A::AbstractVecOrMat,
    beta::Number,
    C::AbstractMatrix,
)
    upper = _chkuplo(uplo)
    (trans == 'N' || trans == 'T' || (trans == 'C' && !(eltype(C) <: Complex))) ||
        throw(ArgumentError("trans argument must be 'N' or 'T', got '$trans'"))
    n = _checksquare(C)
    Am = A isa AbstractVector ? reshape(A, :, 1) : A
    nn = trans == 'N' ? size(Am, 1) : size(Am, 2)
    nn == n || throw(DimensionMismatch("C has size ($n,$n), A has size $(size(A))"))
    T = eltype(C)
    Jabr.syrk!(
        C,
        Am,
        T(alpha),
        T(beta);
        uplo=upper ? :U : :L,
        trans=trans == 'N' ? :N : :T,
        ws=_ws3(T, A, C),
    )
    return C
end
"""
    syrk(uplo, trans, alpha, A) / syrk(uplo, trans, A)
"""
function syrk(uplo::AbstractChar, trans::AbstractChar, alpha::Number, A::AbstractVecOrMat)
    T = _restype(alpha, A)
    n = trans == 'N' ? size(A, 1) : size(A, 2)
    return syrk!(uplo, trans, alpha, A, zero(T), Jabr._zeros_matrix(T, n, n, A))
end
function syrk(uplo::AbstractChar, trans::AbstractChar, A::AbstractVecOrMat)
    return syrk(uplo, trans, one(eltype(A)), A)
end

"""
    herk!(uplo, trans, alpha, A, beta, C)

Hermitian triangle `uplo` of `C = alpha * A * A' + beta * C` (`'N'`) or
`alpha * A' * A + beta * C` (`'C'`), real `alpha` and `beta`.
"""
function herk!(
    uplo::AbstractChar,
    trans::AbstractChar,
    alpha::Real,
    A::AbstractVecOrMat,
    beta::Real,
    C::AbstractMatrix,
)
    upper = _chkuplo(uplo)
    (trans == 'N' || trans == 'C' || (trans == 'T' && !(eltype(C) <: Complex))) ||
        throw(ArgumentError("trans argument must be 'N' or 'C', got '$trans'"))
    n = _checksquare(C)
    Am = A isa AbstractVector ? reshape(A, :, 1) : A
    nn = trans == 'N' ? size(Am, 1) : size(Am, 2)
    nn == n || throw(
        DimensionMismatch(
            "the matrix to update has dimension $n, but the dimension of A is $nn"
        ),
    )
    T = eltype(C)
    Jabr.herk!(
        C,
        Am,
        real(T)(alpha),
        real(T)(beta);
        uplo=upper ? :U : :L,
        trans=trans == 'N' ? :N : :C,
        ws=_ws3(T, A, C),
    )
    return C
end
"""
    herk(uplo, trans, alpha, A) / herk(uplo, trans, A)
"""
function herk(uplo::AbstractChar, trans::AbstractChar, alpha::Real, A::AbstractVecOrMat)
    T = eltype(A)
    n = trans == 'N' ? size(A, 1) : size(A, 2)
    return herk!(uplo, trans, alpha, A, zero(real(T)), Jabr._zeros_matrix(T, n, n, A))
end
function herk(uplo::AbstractChar, trans::AbstractChar, A::AbstractVecOrMat)
    return herk(uplo, trans, one(real(eltype(A))), A)
end

"""
    syr2k!(uplo, trans, alpha, A, B, beta, C)

Triangle `uplo` of `C = alpha*A*transpose(B) + alpha*B*transpose(A) + beta*C`
(`'N'`) or the transposed products (`'T'`).
"""
function syr2k!(
    uplo::AbstractChar,
    trans::AbstractChar,
    alpha::Number,
    A::AbstractVecOrMat,
    B::AbstractVecOrMat,
    beta::Number,
    C::AbstractMatrix,
)
    upper = _chkuplo(uplo)
    (trans == 'N' || trans == 'T' || (trans == 'C' && !(eltype(C) <: Complex))) ||
        throw(ArgumentError("trans argument must be 'N' or 'T', got '$trans'"))
    n = _checksquare(C)
    Am = A isa AbstractVector ? reshape(A, :, 1) : A
    Bm = B isa AbstractVector ? reshape(B, :, 1) : B
    nn = trans == 'N' ? size(Am, 1) : size(Am, 2)
    nn == n || throw(DimensionMismatch("C has size ($n,$n), A has size $(size(A))"))
    size(Bm) == size(Am) ||
        throw(DimensionMismatch("A has size $(size(A)), B has size $(size(B))"))
    T = eltype(C)
    Jabr.syr2k!(
        C,
        Am,
        Bm,
        T(alpha),
        T(beta);
        uplo=upper ? :U : :L,
        trans=trans == 'N' ? :N : :T,
        ws=_ws3(T, A, B, C),
    )
    return C
end
"""
    syr2k(uplo, trans, alpha, A, B) / syr2k(uplo, trans, A, B)
"""
function syr2k(
    uplo::AbstractChar,
    trans::AbstractChar,
    alpha::Number,
    A::AbstractVecOrMat,
    B::AbstractVecOrMat,
)
    T = _restype(alpha, A, B)
    n = trans == 'N' ? size(A, 1) : size(A, 2)
    return syr2k!(uplo, trans, alpha, A, B, zero(T), Jabr._zeros_matrix(T, n, n, A, B))
end
function syr2k(
    uplo::AbstractChar, trans::AbstractChar, A::AbstractVecOrMat, B::AbstractVecOrMat
)
    return syr2k(uplo, trans, one(eltype(A)), A, B)
end

"""
    her2k!(uplo, trans, alpha, A, B, beta, C)

Hermitian triangle of `C = alpha*A*B' + conj(alpha)*B*A' + beta*C` (`'N'`) or
`alpha*A'*B + conj(alpha)*B'*A + beta*C` (`'C'`), real `beta`.
"""
function her2k!(
    uplo::AbstractChar,
    trans::AbstractChar,
    alpha::Number,
    A::AbstractVecOrMat,
    B::AbstractVecOrMat,
    beta::Real,
    C::AbstractMatrix,
)
    upper = _chkuplo(uplo)
    (trans == 'N' || trans == 'C' || (trans == 'T' && !(eltype(C) <: Complex))) ||
        throw(ArgumentError("trans argument must be 'N' or 'C', got '$trans'"))
    n = _checksquare(C)
    Am = A isa AbstractVector ? reshape(A, :, 1) : A
    Bm = B isa AbstractVector ? reshape(B, :, 1) : B
    nn = trans == 'N' ? size(Am, 1) : size(Am, 2)
    nn == n || throw(DimensionMismatch("C has size ($n,$n), A has size $(size(A))"))
    size(Bm) == size(Am) ||
        throw(DimensionMismatch("A has size $(size(A)), B has size $(size(B))"))
    T = eltype(C)
    Jabr.her2k!(
        C,
        Am,
        Bm,
        T(alpha),
        real(T)(beta);
        uplo=upper ? :U : :L,
        trans=trans == 'N' ? :N : :C,
        ws=_ws3(T, A, B, C),
    )
    return C
end
"""
    her2k(uplo, trans, alpha, A, B) / her2k(uplo, trans, A, B)
"""
function her2k(
    uplo::AbstractChar,
    trans::AbstractChar,
    alpha::Number,
    A::AbstractVecOrMat,
    B::AbstractVecOrMat,
)
    T = _restype(alpha, A, B)
    n = trans == 'N' ? size(A, 1) : size(A, 2)
    return her2k!(
        uplo, trans, alpha, A, B, zero(real(T)), Jabr._zeros_matrix(T, n, n, A, B)
    )
end
function her2k(
    uplo::AbstractChar, trans::AbstractChar, A::AbstractVecOrMat, B::AbstractVecOrMat
)
    return her2k(uplo, trans, one(eltype(A)), A, B)
end

for (f, sugar) in ((:trmm, :trmm!), (:trsm, :trsm!))
    fb = Symbol(f, :!)
    @eval begin
        """
            $($(string(fb)))(side, ul, tA, dA, alpha, A, B)

        $($(f === :trmm ? "`B = alpha * op(A) * B` (`'L'`) or `alpha * B * op(A)` (`'R'`)" :
                          "Solve `op(A) * X = alpha * B` (`'L'`) or `X * op(A) = alpha * B` (`'R'`) in place"))
        for triangular `A` (triangle `ul`, unit diagonal when `dA = 'U'`).
        """
        function $fb(
            side::AbstractChar,
            uplo::AbstractChar,
            transa::AbstractChar,
            diag::AbstractChar,
            alpha::Number,
            A::AbstractMatrix,
            B::AbstractMatrix,
        )
            left = _chkside(side)
            upper = _chkuplo(uplo)
            _chktrans(transa)
            _chkdiag(diag)
            m, n = size(B)
            k = _checksquare(A)
            k == (left ? m : n) || throw(
                DimensionMismatch(
                    "size of A, $(size(A)), doesn't match $(left ? "left" : "right") side of B with dims, $(size(B))",
                ),
            )
            T = eltype(B)
            Jabr.$sugar(
                A,
                B,
                T(alpha);
                side=left ? :L : :R,
                uplo=upper ? :U : :L,
                transa=Symbol(transa),
                diag=Symbol(diag),
                ws=_ws3(T, A, B),
            )
            return B
        end
        """
            $($(string(f)))(side, ul, tA, dA, alpha, A, B): the result in a new matrix.
        """
        $f(
            side::AbstractChar,
            uplo::AbstractChar,
            transa::AbstractChar,
            diag::AbstractChar,
            alpha::Number,
            A::AbstractMatrix,
            B::AbstractMatrix,
        ) = $fb(
            side,
            uplo,
            transa,
            diag,
            alpha,
            A,
            copyto!(similar(B, _restype(alpha, A, B)), B),
        )
    end
end

end # module BLAS
