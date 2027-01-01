# Preallocated / in-place direct solve API.
#
# `solve!(x, F, b)` writes the solution into the caller-provided output buffer
# `x` and returns `x`. For square factors (`AbstractNativeLinearAlgebra`,
# `LuFactor`, `KluFactor`, `SparseTriangular`, and `QrFactor` with m == n)
# `solve!(F, b)` overwrites `b` in place via `ldiv!`. For rectangular factors
# (`QrFactor` tall, `LqFactor`, `WideQrFactor`) the input `b` has m rows and the
# output `x` has n rows; pass an explicit `x`. Optional `work` scratch buffers
# avoid temporary allocations for QR/LQ solves; square-factor `solve!` uses the
# existing `ldiv!` in-place kernels (which themselves reuse the caller's buffer;
# any internal permutation scratch is documented in the solve kernels).

function solve! end

# Square factorization types whose `ldiv!(F, b)` mutates `b` in place.
for FT in (
    :AbstractNativeLinearAlgebra,
    :LuFactor,
    :KluFactor,
    :(_SparseAdjOrTrans{<:Any,<:Union{LuFactor,KluFactor}}),
    :(SparseTransposeFactor{<:Any,<:AbstractNativeLinearAlgebra}),
    :(_SparseAdjOrTrans{<:Any,<:SparseTriangular}),
)
    @eval function solve!(x::AbstractVecOrMat, F::$FT, b::AbstractVecOrMat; kwargs...)
        if x isa AbstractVector
            b isa AbstractVector ||
                throw(DimensionMismatch("vector output requires a vector RHS"))
            length(x) == length(b) || throw(
                DimensionMismatch(
                    "output buffer length $(length(x)) does not match RHS length $(length(b))",
                ),
            )
        else
            b isa AbstractMatrix ||
                throw(DimensionMismatch("matrix output requires a matrix RHS"))
            size(x) == size(b) || throw(
                DimensionMismatch(
                    "output buffer size $(size(x)) does not match RHS size $(size(b))"
                ),
            )
        end
        x === b || copyto!(x, b)
        ldiv!(F, x; kwargs...)
        return x
    end
    @eval function solve!(F::$FT, b::AbstractVecOrMat; kwargs...)
        return solve!(b, F, b; kwargs...)
    end
end

function solve!(x::AbstractVecOrMat, F::SparseTriangular, b::AbstractVecOrMat)
    if x isa AbstractVector
        b isa AbstractVector ||
            throw(DimensionMismatch("vector output requires a vector RHS"))
        length(x) == length(b) || throw(
            DimensionMismatch(
                "output buffer length $(length(x)) does not match RHS length $(length(b))",
            ),
        )
    else
        b isa AbstractMatrix ||
            throw(DimensionMismatch("matrix output requires a matrix RHS"))
        size(x) == size(b) || throw(
            DimensionMismatch(
                "output buffer size $(size(x)) does not match RHS size $(size(b))"
            ),
        )
    end
    x === b || copyto!(x, b)
    ldiv!(F, x)
    return x
end
solve!(F::SparseTriangular, b::AbstractVecOrMat) = solve!(b, F, b)

# --- QR (tall/square): input m rows, output n rows --------------------------
function solve!(
    x::AbstractVector, F::QrFactor, b::AbstractVector; work=nothing, parallel=:auto
)
    _resolve_serial(parallel, "the sparse solve")
    Base.require_one_based_indexing(x, b)
    length(b) == F.m || throw(
        DimensionMismatch(
            "RHS length $(length(b)) does not match the $(F.m) rows of the QR factor"
        ),
    )
    length(x) == F.n || throw(
        DimensionMismatch(
            "output length $(length(x)) does not match the $(F.n) columns of the QR factor",
        ),
    )
    if work === nothing
        y = Vector{eltype(x)}(undef, F.m)
        @inbounds for k in 1:F.m
            y[k] = b[F.iprow[k]]
        end
    else
        length(work) == F.m ||
            throw(DimensionMismatch("QR work buffer must have length $(F.m)"))
        y = work
        @inbounds for k in 1:F.m
            y[k] = b[F.iprow[k]]
        end
    end
    return _qr_solve!(F, y, x)
end

function solve!(
    X::AbstractMatrix, F::QrFactor, B::AbstractMatrix; work=nothing, parallel=:auto
)
    _resolve_serial(parallel, "the sparse solve")
    Base.require_one_based_indexing(X, B)
    size(B, 1) == F.m ||
        throw(DimensionMismatch("RHS has $(size(B, 1)) rows; expected $(F.m)"))
    size(X, 1) == F.n ||
        throw(DimensionMismatch("output has $(size(X, 1)) rows; expected $(F.n)"))
    size(X, 2) == size(B, 2) ||
        throw(DimensionMismatch("output has $(size(X, 2)) columns; expected $(size(B, 2))"))
    ncols = size(B, 2)
    if work === nothing
        y = Vector{eltype(X)}(undef, F.m)
        for c in 1:ncols
            @inbounds for k in 1:F.m
                y[k] = B[F.iprow[k], c]
            end
            _qr_solve!(F, y, view(X, :, c))
        end
    elseif work isa AbstractMatrix
        size(work) == (F.m, ncols) ||
            throw(DimensionMismatch("QR work matrix must have size $((F.m, ncols))"))
        for c in 1:ncols
            yc = view(work, :, c)
            @inbounds for k in 1:F.m
                yc[k] = B[F.iprow[k], c]
            end
            _qr_solve!(F, yc, view(X, :, c))
        end
    else
        length(work) == F.m ||
            throw(DimensionMismatch("QR work buffer must have length $(F.m)"))
        for c in 1:ncols
            @inbounds for k in 1:F.m
                work[k] = B[F.iprow[k], c]
            end
            _qr_solve!(F, work, view(X, :, c))
        end
    end
    return X
end

function solve!(F::QrFactor, b::AbstractVector; work=nothing, parallel=:auto)
    F.m == F.n || throw(
        ArgumentError(
            "in-place solve!(F, b) requires a square QR factor; pass solve!(x, F, b)"
        ),
    )
    return solve!(b, F, b; work=work, parallel=parallel)
end
function solve!(F::QrFactor, B::AbstractMatrix; work=nothing, parallel=:auto)
    F.m == F.n || throw(
        ArgumentError(
            "in-place solve!(F, B) requires a square QR factor; pass solve!(X, F, B)"
        ),
    )
    return solve!(B, F, B; work=work, parallel=parallel)
end

# --- LQ (wide): input m rows, output n rows ---------------------------------
function solve!(x::AbstractVector, F::LqFactor, b::AbstractVector; parallel=:auto)
    _resolve_serial(parallel, "the sparse solve")
    Base.require_one_based_indexing(x, b)
    length(b) == F.m || throw(
        DimensionMismatch(
            "RHS length $(length(b)) does not match the $(F.m) rows of the LQ factor"
        ),
    )
    length(x) == F.n || throw(
        DimensionMismatch(
            "output length $(length(x)) does not match the $(F.n) columns of the LQ factor",
        ),
    )
    if pointer(x) == pointer(b)
        # B is a prefix of the aliased output buffer; keep its first m entries
        # and zero the trailing n-m entries.
        @inbounds for i in (F.m + 1):F.n
            x[i] = zero(eltype(x))
        end
    else
        fill!(x, zero(eltype(x)))
        @inbounds for i in 1:F.m
            x[i] = b[i]
        end
    end
    _lq_forward_solve!(F.L, view(x, 1:F.m))
    lmul!(getfield(F, :Q), x)
    # x solves C z = b with C = A[:, q]; un-permute to A's columns (x_A = z[iq]).
    @inbounds for k in 1:F.n
        if F.iq[k] != k
            z = copy(x)
            for i in 1:F.n
                x[i] = z[F.iq[i]]
            end
            break
        end
    end
    return x
end

function solve!(X::AbstractMatrix, F::LqFactor, B::AbstractMatrix; parallel=:auto)
    Base.require_one_based_indexing(X, B)
    size(B, 1) == F.m ||
        throw(DimensionMismatch("RHS has $(size(B, 1)) rows; expected $(F.m)"))
    size(X, 1) == F.n ||
        throw(DimensionMismatch("output has $(size(X, 1)) rows; expected $(F.n)"))
    size(X, 2) == size(B, 2) ||
        throw(DimensionMismatch("output has $(size(X, 2)) columns; expected $(size(B, 2))"))
    for c in axes(B, 2)
        solve!(view(X, :, c), F, view(B, :, c); parallel=parallel)
    end
    return X
end

function solve!(F::LqFactor, b::AbstractVector; parallel=:auto)
    F.m == F.n || throw(
        ArgumentError(
            "in-place solve!(F, b) requires a square LQ factor; pass solve!(x, F, b)"
        ),
    )
    return solve!(b, F, b; parallel=parallel)
end
function solve!(F::LqFactor, B::AbstractMatrix; parallel=:auto)
    F.m == F.n || throw(
        ArgumentError(
            "in-place solve!(F, B) requires a square LQ factor; pass solve!(X, F, B)"
        ),
    )
    return solve!(B, F, B; parallel=parallel)
end

# --- Wide QR: input m rows, output n rows -----------------------------------
function solve!(
    x::AbstractVector, F::WideQrFactor, b::AbstractVector; work=nothing, parallel=:auto
)
    _resolve_serial(parallel, "the sparse solve")
    length(b) == F.m || throw(
        DimensionMismatch(
            "RHS length $(length(b)) does not match the $(F.m) rows of the wide QR factor",
        ),
    )
    length(x) == F.n || throw(
        DimensionMismatch(
            "output length $(length(x)) does not match the $(F.n) columns of the wide QR factor",
        ),
    )
    if pointer(x) == pointer(b)
        @inbounds for i in (F.m + 1):F.n
            x[i] = zero(eltype(x))
        end
    else
        fill!(x, zero(eltype(x)))
        @inbounds for i in 1:F.m
            x[i] = b[i]
        end
    end
    _wide_lsolve!(F, view(x, 1:F.m))
    lmul!(F.Q, x)
    if work === nothing
        tmp = Vector{eltype(x)}(undef, F.n)
        @inbounds for k in 1:F.n
            tmp[F.q[k]] = x[k]
        end
        copyto!(x, tmp)
    else
        length(work) >= F.n ||
            throw(DimensionMismatch("wide QR work buffer must have length at least $(F.n)"))
        work === x && throw(
            ArgumentError("wide QR work buffer must be distinct from the output buffer")
        )
        @inbounds for k in 1:F.n
            work[F.q[k]] = x[k]
        end
        copyto!(x, view(work, 1:F.n))
    end
    return x
end

function solve!(
    X::AbstractMatrix, F::WideQrFactor, B::AbstractMatrix; work=nothing, parallel=:auto
)
    _resolve_serial(parallel, "the sparse solve")
    Base.require_one_based_indexing(X, B)
    size(B, 1) == F.m ||
        throw(DimensionMismatch("RHS has $(size(B, 1)) rows; expected $(F.m)"))
    size(X, 1) == F.n ||
        throw(DimensionMismatch("output has $(size(X, 1)) rows; expected $(F.n)"))
    size(X, 2) == size(B, 2) ||
        throw(DimensionMismatch("output has $(size(X, 2)) columns; expected $(size(B, 2))"))
    if work === nothing
        tmp = Vector{eltype(X)}(undef, F.n)
        for c in axes(X, 2)
            solve!(view(X, :, c), F, view(B, :, c); work=tmp)
        end
    elseif work isa AbstractMatrix
        size(work) == (F.n, size(B, 2)) || throw(
            DimensionMismatch("wide QR work matrix must have size $((F.n, size(B, 2)))")
        )
        for c in axes(X, 2)
            solve!(view(X, :, c), F, view(B, :, c); work=view(work, :, c))
        end
    else
        length(work) >= F.n ||
            throw(DimensionMismatch("wide QR work buffer must have length at least $(F.n)"))
        for c in axes(X, 2)
            solve!(view(X, :, c), F, view(B, :, c); work=work)
        end
    end
    return X
end
