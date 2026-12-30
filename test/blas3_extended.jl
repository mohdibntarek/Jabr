# Extended coverage for the full BLAS-3 surface added in the coverage PR:
# GEMM (TN/TT and complex N/T/C), SYRK/SYR2K/HERK/HER2K, SYMM/HEMM, TRMM/TRSM
# (all side/uplo/trans/diag combinations) on SIMD, complex, generic and strided
# paths, checked against straightforward loop references.

const _EXT_SENTINEL = 7

_ext_rm(M::AbstractMatrix) = vec(permutedims(M))
_ext_mat(v, r, c) = permutedims(reshape(v, c, r))
# One reusable 4-thread workspace per element type (packed workspaces hold
# tens of MB of packing buffers; don't allocate one per check).
const _EXT_WS = Dict{DataType,Any}()
_ext_ws(::Type{T}) where {T} = get!(() -> JB.Workspace(T, 4), _EXT_WS, T)::JB.Workspace{T}

function _ext_unpack(v, rows::Int, cols::Int, ld::Int)
    M = Matrix{eltype(v)}(undef, rows, cols)
    for i in 0:(rows - 1), j in 0:(cols - 1)
        M[i + 1, j + 1] = v[i * ld + j + 1]
    end
    return M
end

function _ext_data(::Type{T}, len::Int, seed::Int) where {T}
    x = Vector{T}(undef, len)
    for i in 1:len
        re = sin(1.3 * i + 2.1 * seed) + 0.25 * cos(0.7 * i - 0.9 * seed)
        x[i] = T <: Complex ? T(re, 0.6 * cos(0.8 * i + seed)) : T(re)
    end
    return x
end

function _ext_tol(::Type{T}) where {T}
    if T === Float64 || T === ComplexF64
        1e-8
    elseif T === Float32 || T === ComplexF32
        5e-3
    elseif T === Float16
        5e-2
    elseif T === BigFloat
        big"1e-45"
    else
        1e-9
    end
end

function _ext_close(got, want, ::Type{T}) where {T}
    isempty(want) && return true
    W = T <: Complex ? ComplexF64 : (T === BigFloat ? BigFloat : Float64)
    R = W <: Complex ? real(W) : W
    scale = one(R) + maximum(abs, W.(want))
    tol = R(_ext_tol(T))
    return maximum(abs.(W.(got) .- W.(want))) <= tol * scale
end

function _ext_mmul(A::AbstractMatrix, B::AbstractMatrix)
    T = promote_type(eltype(A), eltype(B))
    m, k = size(A)
    n = size(B, 2)
    C = zeros(T, m, n)
    for i in 1:m, j in 1:n
        s = zero(T)
        for q in 1:k
            s = muladd(A[i, q], B[q, j], s)
        end
        C[i, j] = s
    end
    return C
end

function _ext_op(A::AbstractMatrix, tr::Char)
    m, n = size(A)
    if tr == 'N'
        return Matrix{eltype(A)}(A)
    elseif tr == 'T'
        B = Matrix{eltype(A)}(undef, n, m)
        for i in 1:n, j in 1:m
            B[i, j] = A[j, i]
        end
        return B
    else
        B = Matrix{eltype(A)}(undef, n, m)
        for i in 1:n, j in 1:m
            B[i, j] = conj(A[j, i])
        end
        return B
    end
end

function _ext_symmat(A::AbstractMatrix, uplo::Char, herm::Bool)
    n = size(A, 1)
    S = Matrix{eltype(A)}(undef, n, n)
    for i in 1:n, j in 1:n
        if (uplo == 'L' && i >= j) || (uplo == 'U' && i <= j)
            S[i, j] = A[i, j]
        else
            v = A[j, i]
            S[i, j] = herm ? conj(v) : v
        end
        if herm && i == j
            S[i, j] = complex(real(S[i, j]))
        end
    end
    return S
end

function _ext_trimat(A::AbstractMatrix, uplo::Char, unit::Bool)
    n = size(A, 1)
    T = Matrix{eltype(A)}(undef, n, n)
    for i in 1:n, j in 1:n
        T[i, j] = if (uplo == 'L' && i > j) || (uplo == 'U' && i < j)
            A[i, j]
        elseif i == j
            unit ? one(eltype(A)) : A[i, j]
        else
            zero(eltype(A))
        end
    end
    return T
end

# Dispatch small strided buffers to force the generic scalar path.
function _ext_maybe_strided(x::Vector{T}, strided::Bool) where {T}
    strided || return x
    buf = fill(T(_EXT_SENTINEL), 2 * length(x))
    buf[1:2:end] .= x
    return view(buf, 1:2:length(buf))
end

function _ext_padded(::Type{T}, rows::Int, cols::Int, ld::Int, seed::Int) where {T}
    x = fill(T(_EXT_SENTINEL), max(rows * ld, 1))
    d = _ext_data(T, rows * cols, seed)
    for i in 0:(rows - 1), j in 0:(cols - 1)
        x[i * ld + j + 1] = d[i * cols + j + 1]
    end
    return x
end

function _ext_pad_ok(x, rows, cols, ld)
    return all(
        x[i * ld + j + 1] == _EXT_SENTINEL for i in 0:(rows - 1) for j in cols:(ld - 1)
    )
end

function _ext_check_gemm(T, ta::Char, tb::Char, m, n, k, alpha, beta, nt, strided)
    ws = _ext_ws(T)
    lda = (ta == 'N' ? k : m) + 2
    ldb = (tb == 'N' ? n : k) + 2
    ldc = n + 2
    arows, acols = ta == 'N' ? (m, k) : (k, m)
    brows, bcols = tb == 'N' ? (k, n) : (n, k)
    A = _ext_padded(T, arows, acols, lda, 11)
    B = _ext_padded(T, brows, bcols, ldb, 12)
    C = _ext_padded(T, m, n, ldc, 13)
    if iszero(beta)
        for i in 0:(m - 1), j in 0:(n - 1)
            C[i * ldc + j + 1] = T(NaN)
        end
    end
    C0 = copy(C)
    W = T <: Complex ? ComplexF64 : (T === BigFloat ? BigFloat : Float64)
    if ta == 'N'
        Aop = zeros(W, m, k)
    else
        Aop = zeros(W, k, m)
    end
    for i in 1:size(Aop, 1), j in 1:size(Aop, 2)
        Aop[i, j] = W(A[(i - 1) * lda + j])
    end
    Bop = zeros(W, brows, bcols)
    for i in 1:brows, j in 1:bcols
        Bop[i, j] = W(B[(i - 1) * ldb + j])
    end
    Aref = _ext_op(Aop, ta)
    Bref = _ext_op(Bop, tb)
    alphaT = T(alpha)
    betaT = T(beta)
    Cref = W.(_ext_unpack(C, m, n, ldc))
    R = W(alphaT) * _ext_mmul(Aref, Bref) + (iszero(betaT) ? zero(Cref) : W(betaT) * Cref)
    Ain = _ext_maybe_strided(A, strided)
    Bin = _ext_maybe_strided(B, strided)
    Cin = _ext_maybe_strided(C, strided)
    JB.gemm!(
        ws,
        Cin,
        ldc,
        Ain,
        lda,
        Bin,
        ldb,
        m,
        n,
        k,
        alphaT,
        betaT;
        transa=ta,
        transb=tb,
        threads=nt,
    )
    Cout = collect(Cin)
    got = _ext_unpack(Cout, m, n, ldc)
    return _ext_close(got, R, T) && _ext_pad_ok(Cout, m, n, ldc)
end

function _ext_check_rank2(
    T, kind::Symbol, uplo::Char, tr::Char, n, k, alpha, beta, nt, strided
)
    ws = _ext_ws(T)
    cols = tr == 'N' ? k : n
    lda = cols + 1
    ldc = n + 2
    A = _ext_padded(T, tr == 'N' ? n : k, cols, lda, 21)
    B = _ext_padded(T, tr == 'N' ? n : k, cols, lda + 1, 22)
    C = _ext_padded(T, n, n, ldc, 23)
    if iszero(beta)
        for i in 0:(n - 1)
            for j in (uplo == 'L' ? (0:i) : (i:(n - 1)))
                C[i * ldc + j + 1] = T(NaN)
            end
        end
    end
    C0 = copy(C)
    W = T <: Complex ? ComplexF64 : (T === BigFloat ? BigFloat : Float64)
    # logical n×k operands
    Aref = zeros(W, n, k)
    Bref = zeros(W, n, k)
    for i in 0:(n - 1), q in 0:(k - 1)
        if tr == 'N'
            Aref[i + 1, q + 1] = W(A[i * lda + q + 1])
            Bref[i + 1, q + 1] = W(B[i * (lda + 1) + q + 1])
        else
            av = W(A[q * lda + i + 1])
            bv = W(B[q * (lda + 1) + i + 1])
            if kind === :herk || kind === :her2k
                av = conj(av)
                bv = conj(bv)
            end
            Aref[i + 1, q + 1] = av
            Bref[i + 1, q + 1] = bv
        end
    end
    # Make Hermitian input matrices from stored logical rows when needed.
    alphaT = T(alpha)
    betaT = T(beta)
    alphaR = real(T)(alpha)
    betaR = real(T)(beta)
    Cref = W.(_ext_unpack(C, n, n, ldc))
    R = zeros(W, n, n)
    if kind === :syrk
        R =
            W(alphaT) * _ext_mmul(Aref, _ext_op(Aref, 'T')) +
            (iszero(betaT) ? zero(Cref) : W(betaT) * Cref)
    elseif kind === :syr2k
        R =
            W(alphaT) *
            (_ext_mmul(Aref, _ext_op(Bref, 'T')) + _ext_mmul(Bref, _ext_op(Aref, 'T'))) +
            (iszero(betaT) ? zero(Cref) : W(betaT) * Cref)
    elseif kind === :herk
        R =
            W(alphaR) * _ext_mmul(Aref, _ext_op(Aref, 'C')) +
            (iszero(betaR) ? zero(Cref) : W(betaR) * Cref)
    else # her2k
        R =
            W(alphaT) * _ext_mmul(Aref, _ext_op(Bref, 'C')) +
            W(conj(alphaT)) * _ext_mmul(Bref, _ext_op(Aref, 'C')) +
            (iszero(betaR) ? zero(Cref) : W(betaR) * Cref)
    end
    if kind === :herk || kind === :her2k
        for i in 1:n
            R[i, i] = complex(real(R[i, i]))
        end
    end
    Ain = _ext_maybe_strided(A, strided)
    Bin = _ext_maybe_strided(B, strided)
    Cin = _ext_maybe_strided(C, strided)
    if kind === :syrk
        JB.syrk!(
            ws, Cin, ldc, Ain, lda, n, k, alphaT, betaT; uplo=uplo, trans=tr, threads=nt
        )
    elseif kind === :syr2k
        JB.syr2k!(
            ws,
            Cin,
            ldc,
            Ain,
            lda,
            Bin,
            lda + 1,
            n,
            k,
            alphaT,
            betaT;
            uplo=uplo,
            trans=tr,
            threads=nt,
        )
    elseif kind === :herk
        JB.herk!(
            ws, Cin, ldc, Ain, lda, n, k, alphaR, betaR; uplo=uplo, trans=tr, threads=nt
        )
    else
        JB.her2k!(
            ws,
            Cin,
            ldc,
            Ain,
            lda,
            Bin,
            lda + 1,
            n,
            k,
            alphaT,
            betaR;
            uplo=uplo,
            trans=tr,
            threads=nt,
        )
    end
    Cout = collect(Cin)
    got = _ext_unpack(Cout, n, n, ldc)
    ok = true
    for i in 1:n, j in 1:n
        if (uplo == 'L' && i >= j) || (uplo == 'U' && i <= j)
            ok &= _ext_close([got[i, j]], [R[i, j]], T)
        else
            ok &= got[i, j] == C0[(i - 1) * ldc + j]
        end
    end
    return ok && _ext_pad_ok(Cout, n, n, ldc)
end

function _ext_check_symm(
    T, herm::Bool, side::Char, uplo::Char, m, n, alpha, beta, nt, strided
)
    ws = _ext_ws(T)
    adim = side == 'L' ? m : n
    A = _ext_padded(T, adim, adim, adim + 1, 31)
    # Fill the unused triangle with junk so it must never be read.
    lda = adim + 1
    for i in 0:(adim - 1), j in 0:(adim - 1)
        if !((uplo == 'L' && i >= j) || (uplo == 'U' && i <= j))
            A[i * lda + j + 1] = T(_EXT_SENTINEL)
        end
    end
    ldb = n + 2
    B = _ext_padded(T, m, n, ldb, 32)
    ldc = n + 2
    C = _ext_padded(T, m, n, ldc, 33)
    if iszero(beta)
        for i in 0:(m - 1), j in 0:(n - 1)
            C[i * ldc + j + 1] = T(NaN)
        end
    end
    W = T <: Complex ? ComplexF64 : (T === BigFloat ? BigFloat : Float64)
    Amat = zeros(W, adim, adim)
    for i in 0:(adim - 1), j in 0:(adim - 1)
        Amat[i + 1, j + 1] = W(A[i * lda + j + 1])
    end
    S = _ext_symmat(Amat, uplo, herm)
    Bmat = zeros(W, m, n)
    for i in 0:(m - 1), j in 0:(n - 1)
        Bmat[i + 1, j + 1] = W(B[i * ldb + j + 1])
    end
    alphaT = T(alpha)
    betaT = T(beta)
    C0 = W.(_ext_unpack(C, m, n, ldc))
    R = side == 'L' ? W(alphaT) * _ext_mmul(S, Bmat) : W(alphaT) * _ext_mmul(Bmat, S)
    R += iszero(betaT) ? zero(C0) : W(betaT) * C0
    Ain = _ext_maybe_strided(A, strided)
    Bin = _ext_maybe_strided(B, strided)
    Cin = _ext_maybe_strided(C, strided)
    f = herm ? JB.hemm! : JB.symm!
    f(
        ws,
        Cin,
        ldc,
        Ain,
        lda,
        Bin,
        ldb,
        m,
        n,
        alphaT,
        betaT;
        side=side,
        uplo=uplo,
        threads=nt,
    )
    Cout = collect(Cin)
    return _ext_close(_ext_unpack(Cout, m, n, ldc), R, T) && _ext_pad_ok(Cout, m, n, ldc)
end

function _ext_check_tri(
    T, trmm::Bool, side::Char, uplo::Char, tr::Char, unit::Bool, m, n, alpha, nt, strided
)
    ws = _ext_ws(T)
    adim = side == 'L' ? m : n
    lda = adim + 1
    A = _ext_padded(T, adim, adim, lda, 41)
    # Junk unused triangle and unit diagonal.
    for i in 0:(adim - 1), j in 0:(adim - 1)
        valid = (uplo == 'L' && i >= j) || (uplo == 'U' && i <= j)
        if !valid || (unit && i == j)
            A[i * lda + j + 1] = T(_EXT_SENTINEL)
        elseif i == j
            A[i * lda + j + 1] = T(4)
        else
            A[i * lda + j + 1] /= T(adim)
        end
    end
    ldx = n + 2
    X0 = _ext_padded(T, m, n, ldx, 42)
    X = copy(X0)
    W = T <: Complex ? ComplexF64 : (T === BigFloat ? BigFloat : Float64)
    Amat = zeros(W, adim, adim)
    for i in 0:(adim - 1), j in 0:(adim - 1)
        Amat[i + 1, j + 1] = W(A[i * lda + j + 1])
    end
    Tm = _ext_trimat(Amat, uplo, unit)
    Top = _ext_op(Tm, tr)
    X0m = zeros(W, m, n)
    for i in 0:(m - 1), j in 0:(n - 1)
        X0m[i + 1, j + 1] = W(X0[i * ldx + j + 1])
    end
    Ain = _ext_maybe_strided(A, strided)
    Xin = _ext_maybe_strided(X, strided)
    alphaT = T(alpha)
    if trmm
        JB.trmm!(
            ws,
            Ain,
            lda,
            Xin,
            ldx,
            m,
            n,
            alphaT;
            side=side,
            uplo=uplo,
            transa=tr,
            diag=unit ? 'U' : 'N',
            threads=nt,
        )
        Xout = collect(Xin)
        Xm = _ext_unpack(Xout, m, n, ldx)
        R = side == 'L' ? W(alphaT) * _ext_mmul(Top, X0m) : W(alphaT) * _ext_mmul(X0m, Top)
        return _ext_close(Xm, R, T) && _ext_pad_ok(Xout, m, n, ldx)
    else
        JB.trsm!(
            ws,
            Ain,
            lda,
            Xin,
            ldx,
            m,
            n,
            alphaT;
            side=side,
            uplo=uplo,
            transa=tr,
            diag=unit ? 'U' : 'N',
            threads=nt,
        )
        Xout = collect(Xin)
        Xm = _ext_unpack(Xout, m, n, ldx)
        L = side == 'L' ? _ext_mmul(Top, Xm) : _ext_mmul(Xm, Top)
        R = W(alphaT) * X0m
        return _ext_close(L, R, T) && _ext_pad_ok(Xout, m, n, ldx)
    end
end

@testset "Extended BLAS-3 kernels" begin
    # Small full-variant matrix over fast SIMD, complex, generic, and strided paths.
    variants = [
        (Float64, false),
        (Float32, false),
        (ComplexF64, false),
        (ComplexF32, false),
        (BigFloat, false),
        (Float16, false),
        (Float64, true),
        (ComplexF64, true),
    ]
    for (T, strided) in variants
        transes = T <: Complex ? ('N', 'T', 'C') : ('N', 'T')
        ws = _ext_ws(T)
        for nt in (1, 4)
            # GEMM all orientations, alpha/beta edge + general.
            for ta in transes, tb in transes
                @test _ext_check_gemm(T, ta, tb, 6, 5, 4, 1.2, 0.3, nt, strided)
            end
            for (alpha, beta) in ((0.0, 0.0), (0.0, 0.5), (1.0, 1.0), (-0.5, 0.5))
                @test _ext_check_gemm(
                    T, 'N', transes[end], 5, 4, 3, alpha, beta, nt, strided
                )
            end
            # Rank-k variants.
            for uplo in ('L', 'U')
                for tr in ('N', 'T')
                    @test _ext_check_rank2(T, :syrk, uplo, tr, 6, 4, 1.2, 0.4, nt, strided)
                end
                for tr in ('N', 'T')
                    @test _ext_check_rank2(T, :syr2k, uplo, tr, 6, 4, 1.2, 0.4, nt, strided)
                end
                for tr in ('N', 'C')
                    @test _ext_check_rank2(T, :herk, uplo, tr, 6, 4, 1.1, 0.4, nt, strided)
                    @test _ext_check_rank2(T, :her2k, uplo, tr, 6, 4, 1.1, 0.4, nt, strided)
                end
            end
            # SYMM / HEMM.
            for side in ('L', 'R'), uplo in ('L', 'U'), herm in (false, true)
                @test _ext_check_symm(T, herm, side, uplo, 5, 4, 1.2, 0.3, nt, strided)
            end
            for side in ('L', 'R'), uplo in ('L', 'U')
                @test _ext_check_symm(T, false, side, uplo, 5, 4, 0.0, 0.5, nt, strided)
            end
            # TRMM / TRSM all side/uplo/trans/diag.
            for side in ('L', 'R'), uplo in ('L', 'U'), tr in transes, unit in (false, true)
                @test _ext_check_tri(T, true, side, uplo, tr, unit, 5, 4, 1.2, nt, strided)
                @test _ext_check_tri(T, false, side, uplo, tr, unit, 5, 4, 1.2, nt, strided)
            end
            for side in ('L', 'R'), uplo in ('L', 'U'), trmm in (true, false)
                @test _ext_check_tri(
                    T, trmm, side, uplo, 'N', false, 5, 4, 0.0, nt, strided
                )
                @test _ext_check_tri(
                    T, trmm, side, uplo, 'N', false, 5, 4, 1.0, nt, strided
                )
            end
        end
    end

    # Larger/blocked paths for the new orientation and triangle variants.
    for T in (Float64, Float32, ComplexF64)
        mc, nc, kc = JB._mc(T), JB._nc(T), JB._kc(T)
        @test _ext_check_gemm(T, 'T', 'N', 7, 5, kc + 3, 1.1, 0.2, 4, false)
        @test _ext_check_gemm(T, 'T', 'T', 7, 5, kc + 3, 1.1, 0.0, 1, false)
        @test _ext_check_gemm(T, 'N', 'N', 5, nc + 1, 5, 0.7, 0.1, 1, false)
        @test _ext_check_rank2(T, :syrk, 'U', 'T', 7, kc + 3, 1.1, 0.3, 1, false)
        @test _ext_check_rank2(T, :syr2k, 'U', 'N', 7, kc + 3, 1.1, 0.3, 1, false)
        @test _ext_check_rank2(
            T,
            T <: Complex ? :herk : :syrk,
            'U',
            T <: Complex ? 'C' : 'T',
            7,
            kc + 3,
            1.1,
            0.3,
            4,
            false,
        )
        if T <: Complex
            @test _ext_check_rank2(T, :her2k, 'L', 'C', 7, kc + 3, 1.1, 0.3, 4, false)
        end
        @test _ext_check_symm(T, T <: Complex, 'L', 'U', 5, nc + 1, 0.9, 0.2, 1, false)
        @test _ext_check_symm(T, T <: Complex, 'R', 'L', 5, nc + 1, 0.9, 0.2, 1, false)
    end

    for T in (Float64, ComplexF64)
        nb = JB.NB_TRSM
        for nt in (1, 4)
            @test _ext_check_tri(T, true, 'L', 'L', 'N', false, nb + 5, 5, 1.1, nt, false)
            @test _ext_check_tri(T, false, 'L', 'U', 'N', false, nb + 5, 5, 0.8, nt, false)
            @test _ext_check_tri(T, true, 'R', 'U', 'N', false, 5, nb + 5, 1.0, nt, false)
            @test _ext_check_tri(T, false, 'R', 'L', 'N', false, 5, nb + 5, 0.9, nt, false)
        end
    end

    # Recursive TRSM path (n > TRSM_REC_MIN) with generic and complex data.
    for T in (Float64, ComplexF64)
        n = JB.TRSM_REC_MIN + 3
        for (uplo, side, tr) in (('L', 'L', 'N'), ('U', 'L', 'N'))
            @test _ext_check_tri(T, false, side, uplo, tr, false, n, 2, 0.75, 1, false)
        end
    end

    # Threaded TRSM/TRMM column-split path (nrhs large enough for 4 workers).
    for T in (Float64, Float32)
        n = 3 * JB.NB_TRSM + 7
        @test _ext_check_tri(T, false, 'L', 'L', 'N', false, n, 64, 1.0, 4, false)
        @test _ext_check_tri(T, false, 'L', 'U', 'N', false, n, 64, 1.0, 4, false)
        @test _ext_check_tri(T, true, 'L', 'L', 'N', false, n, 64, 1.0, 4, false)
    end

    # Tall-skinny threaded GEMM (row split) and left TRSM/TRMM with few RHS
    # (serial solve, threaded trailing updates).
    for T in (Float64, ComplexF64)
        for ta in ('N', 'T')
            @test _ext_check_gemm(T, ta, 'N', 1003, 7, 300, 1.0, 0.0, 4, false)
        end
        for trmm in (true, false), uplo in ('L', 'U')
            @test _ext_check_tri(T, trmm, 'L', uplo, 'N', false, 600, 8, 1.0, 4, false)
        end
    end

    # Results are bitwise identical across thread counts (strip boundaries
    # must not change rounding, including complex edge tiles). Needs >= 4
    # threads to actually exercise the threaded paths.
    Threads.nthreads() >= 4 ||
        @warn "determinism checks need JULIA_NUM_THREADS >= 4; threaded paths not exercised"
    for T in (Float64, Float32, ComplexF64, ComplexF32),
        trmm in (true, false), side in ('L', 'R'), uplo in ('L', 'U'),
        (m, n) in
        ((200, 100), (100, 200), (600, 8), (700, 90), (37, 300), (300, 37), (24, 4133))

        ad = side == 'L' ? m : n
        A = [T(i == j ? 4 : sin(i + 2j) / ad) for i in 1:ad for j in 1:ad]
        X1 = [T(cos(0.3i)) for i in 1:(m * n)]
        X4 = copy(X1)
        f = trmm ? JB.trmm! : JB.trsm!
        f(_ext_ws(T), A, ad, X1, n, m, n; side=side, uplo=uplo, threads=1)
        f(_ext_ws(T), A, ad, X4, n, m, n; side=side, uplo=uplo, threads=4)
        @test X1 == X4
    end

    # Threaded SYRK/HERK with balanced triangular strips across several NC
    # panels: bitwise equal to serial, repeatedly (guards packed-B slot races).
    for T in (Float64, ComplexF64)
        n = JB._nc(T) + 77
        k = JB._kc(T) + 9
        A = [T(sin(i)) for i in 1:(n * k)]
        for uplo in ('L', 'U')
            C1 = zeros(T, n * n)
            if T <: Complex
                JB.herk!(_ext_ws(T), C1, n, A, k, n, k; uplo=uplo, threads=1)
            else
                JB.syrk!(_ext_ws(T), C1, n, A, k, n, k; uplo=uplo, threads=1)
            end
            for _ in 1:3
                C4 = zeros(T, n * n)
                if T <: Complex
                    JB.herk!(_ext_ws(T), C4, n, A, k, n, k; uplo=uplo, threads=4)
                else
                    JB.syrk!(_ext_ws(T), C4, n, A, k, n, k; uplo=uplo, threads=4)
                end
                @test C1 == C4
            end
        end
    end

    # Threaded right-side TRSM/TRMM row-split path. Each task owns only an
    # NB_TRSM-wide packed-B slot while its GEMM updates span many more
    # columns; this used to overflow into neighbouring tasks' slots.
    for T in (Float64, ComplexF64)
        n = 9 * JB.NB_TRSM + 5
        for trmm in (true, false), uplo in ('L', 'U'), tr in ('N', T <: Complex ? 'C' : 'T')
            @test _ext_check_tri(T, trmm, 'R', uplo, tr, false, 64, n, 1.0, 4, false)
        end
    end
end

@testset "Rank-k BLAS-compatibility corner cases" begin
    # Real SYRK/SYR2K: 'C' is a synonym for 'T'.
    ws = JB.Workspace(Float64, 1)
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]   # 3x2, used transposed (n=2, k=3)
    b = [-1.0, 0.5, 2.0, 1.0, 0.0, 3.0]
    c1 = zeros(4)
    c2 = zeros(4)
    JB.syrk!(ws, c1, 2, a, 2, 2, 3; trans='T')
    JB.syrk!(ws, c2, 2, a, 2, 2, 3; trans='C')
    @test c1 == c2
    JB.syr2k!(ws, c1, 2, a, 2, b, 2, 2, 3; uplo='U', trans='T')
    JB.syr2k!(ws, c2, 2, a, 2, b, 2, 2, 3; uplo='U', trans='C')
    @test c1 == c2
    # HERK/HER2K with alpha=0 or k=0 and beta=1 leave C (diagonal too) untouched.
    wsc = JB.Workspace(ComplexF64, 1)
    ac = fill(1.0 + 1.0im, 4)
    c0 = [1.0 + 0.5im, 2.0 + 3.0im, 4.0 + 5.0im, 6.0 - 0.25im]
    for (k, alpha) in ((0, 1.0), (2, 0.0))
        c = copy(c0)
        JB.herk!(wsc, c, 2, ac, 2, 2, k, alpha, 1.0)
        @test c == c0
        JB.her2k!(wsc, c, 2, ac, 2, ac, 2, 2, k, complex(alpha), 1.0; uplo='U')
        @test c == c0
    end
end

@testset "Extended kernel argument validation" begin
    ws = JB.Workspace(Float64, 2)
    v = zeros(16)
    # Invalid option characters.
    @test_throws ArgumentError JB.gemm!(ws, v, 2, v, 2, v, 2, 2, 2, 2; transa='X')
    @test_throws ArgumentError JB.syrk!(ws, v, 2, v, 2, 2, 2; uplo='X')
    vc = zeros(ComplexF64, 16)
    wsc = JB.Workspace(ComplexF64, 2)
    @test_throws ArgumentError JB.syrk!(wsc, vc, 2, vc, 2, 2, 2; trans='C')
    @test_throws ArgumentError JB.syr2k!(wsc, vc, 2, vc, 2, vc, 2, 2, 2; trans='C')
    @test_throws ArgumentError JB.herk!(wsc, vc, 2, vc, 2, 2, 2; trans='T')
    @test_throws ArgumentError JB.herk!(wsc, vc, 2, vc, 2, 2, 2, 1.0 + 0.5im, 0.0)
    @test_throws ArgumentError JB.her2k!(wsc, vc, 2, vc, 2, vc, 2, 2, 2, 1.0, 0.5im)
    @test_throws ArgumentError JB.her2k!(wsc, vc, 2, vc, 2, vc, 2, 2, 2; trans='T')
    @test_throws ArgumentError JB.symm!(ws, v, 2, v, 2, v, 2, 2, 2; side='X')
    @test_throws ArgumentError JB.hemm!(ws, v, 2, v, 2, v, 2, 2, 2; uplo='X')
    @test_throws ArgumentError JB.trmm!(ws, v, 2, v, 2, 2, 2; side='X')
    @test_throws ArgumentError JB.trsm!(ws, v, 2, v, 2, 2, 2; diag='X')
    # Dimension checks.
    @test_throws DimensionMismatch JB.syrk!(ws, v, 1, v, 2, 2, 2)
    @test_throws DimensionMismatch JB.syrk!(ws, v, 2, v, 1, 2, 2)
    @test_throws DimensionMismatch JB.syr2k!(ws, v, 2, v, 2, v, 1, 2, 2)
    @test_throws DimensionMismatch JB.symm!(ws, v, 1, v, 2, v, 2, 2, 2)
    @test_throws DimensionMismatch JB.hemm!(ws, v, 2, v, 2, v, 1, 2, 2)
    @test_throws DimensionMismatch JB.trmm!(ws, v, 1, v, 2, 2, 2)
    @test_throws DimensionMismatch JB.trsm!(ws, v, 2, v, 1, 2, 2)
    @test_throws ArgumentError JB.symm!(ws, v, 2, v, 2, v, 2, 2, 2; threads=0)
    @test_throws ArgumentError JB.trmm!(ws, v, 2, v, 2, 2, 2; threads=3)
    @test_throws ArgumentError JB.herk!(ws, v, 2, v, 2, -1, 2)
    @test_throws ArgumentError JB.her2k!(ws, v, 2, v, 2, v, 2, 2, -1)
end
