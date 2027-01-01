using Test
using Jabr
using LinearAlgebra

# A custom AbstractMatrix with no strided storage; exercises generic fallbacks.
struct SlowMatrix{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.size(A::SlowMatrix) = size(A.data)
Base.getindex(A::SlowMatrix, i::Int, j::Int) = A.data[i, j]
Base.setindex!(A::SlowMatrix, v, i::Int, j::Int) = (A.data[i, j] = v)
slow(A::AbstractMatrix) = SlowMatrix(Matrix(A))

function sym_from_tri(A, uplo::Symbol)
    n = size(A, 1)
    S = zeros(eltype(A), n, n)
    for j in 1:n, i in 1:n
        if i == j
            S[i, j] = A[i, i]
        elseif (uplo === :L && i > j) || (uplo === :U && i < j)
            S[i, j] = A[i, j]
        else
            S[i, j] = A[j, i]
        end
    end
    return S
end

function herm_from_tri(A, uplo::Symbol)
    n = size(A, 1)
    H = zeros(eltype(A), n, n)
    for j in 1:n, i in 1:n
        if i == j
            H[i, j] = complex(real(A[i, i]))
        elseif (uplo === :L && i > j) || (uplo === :U && i < j)
            H[i, j] = A[i, j]
        else
            H[i, j] = conj(A[j, i])
        end
    end
    return H
end

function tri_dense(A, uplo::Symbol, tr::Symbol, diag::Symbol)
    n = size(A, 1)
    T = eltype(A)
    X = zeros(T, n, n)
    for j in 1:n, i in 1:n
        if (uplo === :L && i >= j) || (uplo === :U && i <= j)
            X[i, j] = (i == j && diag === :U) ? one(T) : A[i, j]
        end
    end
    tr === :N && return X
    tr === :T && return Matrix(transpose(X))
    return Matrix(adjoint(X))
end

rm(x::AbstractMatrix) = Jabr.RowMajorMatrix(vec(permutedims(x)), size(x)...)

@testset "Matrix wrappers and conversions" begin
    for T in (Float64, ComplexF64)
        A = rand(T, 4, 5)
        cm = colmajor(A)
        @test cm isa ColMajorMatrix
        @test size(cm) == size(A)
        @test Matrix(cm) == A
        @test parent(cm) === parent(cm)
        @test pointer(parent(cm)) == pointer(A)
        @test pointer(cm) == pointer(A)
        @test pointer(unbox(cm)) == pointer(A)
        @test Matrix(unbox(cm)) == A
        @test strides(cm) == (1, 4)
        @test stride(cm, 1) == 1 && stride(cm, 2) == 4

        rmT = rowmajor(transpose(A))
        @test rmT isa RowMajorMatrix
        @test size(rmT) == (5, 4)
        @test Matrix(rmT) == transpose(A)
        @test pointer(parent(rmT)) == pointer(A)
        @test Matrix(unbox(rmT)) == transpose(A)
        @test strides(rmT) == (4, 1)
        @test similar(rmT) isa RowMajorMatrix{T}
        @test similar(rmT, Float32) isa RowMajorMatrix{Float32}
        @test similar(rmT, Float32, 3) isa Vector{Float32}

        # explicit construction and copies
        rA = rm(A)
        @test Matrix(RowMajorMatrix(A)) == A
        @test Matrix(ColMajorMatrix(A)) == A
        @test copy(rA) == A
        @test Array(rA) == A
        @test Matrix(A) == A
        rA[2, 3] = T(7)
        @test rA[2, 3] == T(7) && parent(rA)[(2 - 1) * 5 + 3] == T(7)
        cm[3, 2] = T(8)
        @test cm[3, 2] == T(8) && A[3, 2] == T(8)

        # padded wrapper
        buf = zeros(T, 2 * 5) # 2x4 with ld=5
        rp = RowMajorMatrix(buf, 2, 4; ld=5)
        @test rp[2, 4] == 0 && length(buf) == 10
        @test strides(rp) == (5, 1)
        @test_throws ArgumentError unbox(rp)
        cb = zeros(T, 17) # 2x4 column-major with ld=5
        cp = ColMajorMatrix(cb, 2, 4; ld=5)
        @test strides(cp) == (1, 5)
        @test_throws ArgumentError unbox(cp)

        # validation
        @test_throws ArgumentError RowMajorMatrix(buf, -1, 2)
        @test_throws DimensionMismatch RowMajorMatrix(buf, 2, 4; ld=3)
        @test_throws DimensionMismatch RowMajorMatrix(zeros(T, 3), 2, 2)
        @test_throws DimensionMismatch ColMajorMatrix(zeros(T, 3), 2, 2)
        @test_throws DimensionMismatch ColMajorMatrix(zeros(T, 5), 2, 2; ld=1)
        @test_throws DimensionMismatch RowMajorMatrix(zeros(T, 4), 2, 2; ld=3)

        # row-major/column-major reinterpretation of the same flat buffer
        rTrans = rowmajor(vec(A), size(A, 2), size(A, 1); ld=4)
        @test Matrix(rTrans) == transpose(A)
        @test pointer(parent(rTrans)) == pointer(A)
    end

    # complex adjoint is not representable zero-copy as a real buffer
    Ac = rand(ComplexF64, 3, 4)
    rc = rm(Ac)
    @test_throws ArgumentError colmajor(adjoint(rc))
    @test_throws ArgumentError rowmajor(adjoint(Ac))
    @test Matrix(rowmajor(transpose(Ac))) == transpose(Ac)
    @test_throws ArgumentError rowmajor(Matrix(Ac))
    @test_throws ArgumentError colmajor(rm(rand(2, 2)))

    # zero-size conversions
    for (r, c) in ((0, 0), (0, 3), (3, 0))
        E = zeros(Float64, r, c)
        @test size(colmajor(E)) == (r, c)
        @test size(rowmajor(transpose(E))) == (c, r)
    end

    # LinearAlgebra integration for the wrapper types (no ambiguities)
    @test isempty(Test.detect_ambiguities(Jabr, LinearAlgebra; recursive=false))
    A = rand(4, 5)
    B = rand(5, 3)
    rC = rm(zeros(4, 3))
    mul!(rC, rm(A), rm(B))
    @test Matrix(rC) ≈ A * B
    cmC = colmajor(zeros(4, 3))
    mul!(cmC, colmajor(A), colmajor(B))
    @test Matrix(cmC) ≈ A * B
    Cplain = zeros(4, 3)
    mul!(Cplain, rm(A), rm(B))
    @test Cplain ≈ A * B
    # lmul! / rmul!
    Sq = rand(4, 4)
    rX = rm(rand(4, 3))
    X = Matrix(rX)
    lmul!(rm(Sq), rX)
    @test Matrix(rX) ≈ Sq * X
    rB = rm(rand(3, 3))
    Bm = Matrix(rB)
    rX2 = rm(rand(4, 3))
    X2 = Matrix(rX2)
    rmul!(rX2, rB)
    @test Matrix(rX2) ≈ X2 * Bm
    # ldiv!/rdiv! with triangular wrappers around our types
    L = Matrix(tril(rand(4, 4)))
    for i in 1:4
        L[i, i] += 4
    end
    Xb = rand(4, 3)
    cmL = colmajor(copy(L))
    cmX = colmajor(copy(Xb))
    ldiv!(LowerTriangular(cmL), cmX)
    @test Matrix(cmX) ≈ L \ Xb
    U = Matrix(triu(rand(4, 4)))
    for i in 1:4
        U[i, i] += 4
    end
    cmU = colmajor(copy(U))
    cmX2 = colmajor(copy(Xb))
    ldiv!(UpperTriangular(cmU), cmX2)
    @test Matrix(cmX2) ≈ U \ Xb
    A2 = rand(3, 4)
    U3 = Matrix(triu(rand(4, 4)))
    for i in 1:4
        U3[i, i] += 4
    end
    cmA = colmajor(copy(A2))
    cmU3 = colmajor(copy(U3))
    rdiv!(cmA, UpperTriangular(cmU3))
    @test Matrix(cmA) ≈ A2 / U3
end

@testset "GEMM sugar" begin
    for T in (Float64, ComplexF64, Float32, ComplexF32)
        tol = T <: Union{Float32,ComplexF32} ? 8e-4 : 1e-8
        α = T <: Complex ? T(1.2, -0.3) : T(1.2)
        β = T <: Complex ? T(-0.4, 0.2) : T(-0.3)
        A = rand(T, 7, 5)
        B = rand(T, 5, 4)
        C0 = rand(T, 7, 4)
        for (name, AA, BB) in (
            ("NN", A, B),
            ("NT", A, transpose(rand(T, 4, 5))),
            ("TN", transpose(rand(T, 5, 7)), B),
        )
            m, n = size(AA, 1), size(BB, 2)
            C = rand(T, m, n)
            Cref = α * AA * BB + β * C
            gemm!(C, AA, BB, α, β; threads=1)
            @test isapprox(C, Cref; atol=tol, rtol=tol)
            C = rand(T, m, n)
            Cref = α * AA * BB + β * C
            gemm!(C, AA, BB, α, β; threads=4)
            @test isapprox(C, Cref; atol=tol, rtol=tol)
        end
        if T <: Complex
            Bc = rand(T, 4, 5)
            C = rand(T, 7, 4)
            Cref = α * A * adjoint(Bc) + β * C
            gemm!(C, A, adjoint(Bc), α, β)
            @test isapprox(C, Cref; atol=tol, rtol=tol)
            B2 = rand(T, 4, 7)
            C2 = rand(T, 5, 4)
            C2ref = α * adjoint(A) * adjoint(B2) + β * C2
            gemm!(C2, adjoint(A), adjoint(B2), α, β)
            @test isapprox(C2, C2ref; atol=tol, rtol=tol)
        else
            C = rand(T, 7, 4)
            Cref = α * A * adjoint(transpose(B)) + β * C
            gemm!(C, A, adjoint(transpose(B)), α, β)
            @test isapprox(C, Cref; atol=tol, rtol=tol)
        end
        # padded output and padded operand views
        Cpad = zeros(T, 10, 7)
        Cv = view(Cpad, 2:8, 2:5)
        C0 = rand(T, 7, 4)
        copyto!(Cv, C0)
        gemm!(Cv, A, B, α, β; threads=1)
        @test isapprox(Matrix(Cv), α * A * B + β * C0; atol=tol, rtol=tol)
        Apad = zeros(T, 9, 7)
        Av = view(Apad, 2:8, 2:6)
        copyto!(Av, A)
        Bpad = zeros(T, 7, 6)
        Bv = view(Bpad, 2:6, 2:5)
        copyto!(Bv, B)
        copyto!(Cv, C0)
        gemm!(Cv, Av, Bv, α, β)
        @test isapprox(Matrix(Cv), α * A * B + β * C0; atol=tol, rtol=tol)
        # RowMajor/ColMajor wrappers
        rA = rm(A)
        rB = rm(B)
        rC = rm(copy(C0))
        gemm!(rC, rA, rB, α, β)
        @test isapprox(Matrix(rC), α * A * B + β * C0; atol=tol, rtol=tol)
        cmC = colmajor(copy(C0))
        gemm!(cmC, colmajor(A), colmajor(B), α, β)
        @test isapprox(Matrix(cmC), α * A * B + β * C0; atol=tol, rtol=tol)
        # transposed output wrapper
        P = rand(T, 4, 7)
        P0 = copy(P)
        Cwrap = transpose(P)
        gemm!(Cwrap, A, B, α, β)
        @test isapprox(P, transpose(α * A * B + β * transpose(P0)); atol=tol, rtol=tol)
        if T <: Complex
            P2 = rand(T, 4, 7)
            P20 = copy(P2)
            Cwrap2 = adjoint(P2)
            gemm!(Cwrap2, A, B, α, β)
            @test isapprox(P2, adjoint(α * A * B + β * adjoint(P20)); atol=tol, rtol=tol)
        end
        # column-major mapping for NT on plain matrices
        Bt = rand(T, 4, 5)
        C = rand(T, 7, 4)
        Cref = α * A * transpose(Bt) + β * C
        gemm!(C, A, transpose(Bt), α, β)
        @test isapprox(C, Cref; atol=tol, rtol=tol)
        # keyword/positional forms and non-mutating wrapper
        C = rand(T, 7, 4)
        Cref = A * B
        gemm!(C, A, B; alpha=one(T), beta=zero(T))
        @test isapprox(C, Cref; atol=tol, rtol=tol)
        @test isapprox(gemm(A, B), Cref; atol=tol, rtol=tol)
        @test isapprox(gemm(A, B, α), α * Cref; atol=tol, rtol=tol)
    end
    # alpha = 0, k = 0, beta = 0 NaN semantics and empty dimensions
    C = fill(NaN, 3, 4)
    A0 = rand(3, 0)
    B0 = rand(0, 4)
    gemm!(C, A0, B0, 1.0, 0.0)
    @test all(iszero, C)
    gemm!(C, rand(3, 2), rand(2, 4), 0.0, 0.0)
    @test all(iszero, C)
    C = rand(3, 4)
    C0 = copy(C)
    gemm!(C, rand(3, 2), rand(2, 4), 0.0, 2.0)
    @test C == 2 * C0
    @test size(gemm(zeros(0, 3), zeros(3, 4))) == (0, 4)
    @test size(gemm(zeros(3, 0), zeros(0, 4))) == (3, 4)
    # generic eltypes and fallback matrix type
    for T in (Rational{Int}, BigFloat, Float16)
        gm(r, c) = T === Rational{Int} ? T.(rand(-3:3, r, c)) : T.(rand(r, c))
        A = gm(4, 3)
        B = gm(3, 2)
        C = gm(4, 2)
        C0 = copy(C)
        α = T === Rational{Int} ? T(1 // 2) : T(1.2)
        β = T === Rational{Int} ? T(-1 // 4) : T(-0.3)
        gemm!(C, A, B, α, β)
        ref = α * A * B + β * C0
        @test T === Rational{Int} ? C == ref : isapprox(C, ref; atol=0.1, rtol=0.1)
        Cs = SlowMatrix(Matrix{T}(C0))
        gemm!(Cs, slow(A), slow(B), α, β)
        @test if T === Rational{Int}
            Cs.data == ref
        else
            isapprox(Cs.data, ref; atol=0.1, rtol=0.1)
        end
    end
    # validation / error paths
    @test_throws DimensionMismatch gemm!(zeros(2, 3), rand(2, 4), rand(5, 3))
    err = try
        gemm!(zeros(2, 3), rand(2, 4), rand(5, 3))
        nothing
    catch e
        e
    end
    @test err isa DimensionMismatch &&
        occursin("gemm!", err.msg) &&
        occursin("C is", err.msg)
    @test_throws ArgumentError gemm!(
        zeros(Float32, 2, 2), rand(Float64, 2, 2), rand(Float64, 2, 2)
    )
    @test_throws ArgumentError gemm!(zeros(2, 2), rand(2, 2), rand(2, 2); threads=0)
    @test_throws ArgumentError gemm!(
        zeros(2, 2), rand(2, 2), rand(2, 2); ws=Jabr.JuliaBlas3.Workspace(Float32, 1)
    )
    @test_throws ArgumentError gemm!(
        zeros(2, 2),
        rand(2, 2),
        rand(2, 2);
        threads=2,
        ws=Jabr.JuliaBlas3.Workspace(Float64, 1),
    )
end

@testset "SYRK/HERK/SYR2K/HER2K sugar" begin
    for T in (Float64, ComplexF64, Float32)
        tol = T === Float32 ? 8e-4 : 1e-8
        α = T <: Complex ? T(1.2, 0.3) : T(1.2)
        β = T <: Complex ? T(-0.4, 0.1) : T(-0.3)
        As = rand(T, 6, 4)
        for uplo in (:L, :U), tr in (:N, :T)
            AA = tr === :N ? As : transpose(As)
            # use a nonzero C
            C0 = rand(T, 6, 6)
            R = α * (tr === :N ? AA * transpose(AA) : transpose(AA) * AA) + β * C0
            for nt in (1, 4)
                C = copy(C0)
                syrk!(C, AA, α, β; uplo=uplo, trans=tr, threads=nt)
                sel = uplo === :L ? tril(C) : triu(C)
                selref = uplo === :L ? tril(R) : triu(R)
                @test isapprox(sel, selref; atol=tol, rtol=tol)
                rC = rm(copy(C0))
                syrk!(rC, AA, α, β; uplo=uplo, trans=tr, threads=nt)
                got = Matrix(rC)
                @test isapprox(
                    uplo === :L ? tril(got) : triu(got), selref; atol=tol, rtol=tol
                )
            end
            # transposed output wrapper
            P = rand(T, 6, 6)
            Cwrap = transpose(P)
            copyto!(Cwrap, C0)
            syrk!(Cwrap, AA, α, β; uplo=uplo, trans=tr)
            got = Matrix(Cwrap)
            sel = uplo === :L ? tril(got) : triu(got)
            selref = uplo === :L ? tril(R) : triu(R)
            @test isapprox(sel, selref; atol=tol, rtol=tol)
            # input wrappers: transpose/adjoint/RowMajorMatrix
            base = tr === :N ? rand(T, 4, 6) : As
            wrappers = if tr === :N
                (transpose(base), adjoint(base), rm(As))
            else
                (transpose(base), adjoint(base), rm(transpose(base)))
            end
            for Ain in wrappers
                C = copy(C0)
                syrk!(C, Ain, α, β; uplo=uplo, trans=tr)
                R2 = α * (tr === :N ? Ain * transpose(Ain) : transpose(Ain) * Ain) + β * C0
                @test isapprox(
                    uplo === :L ? tril(C) : triu(C),
                    uplo === :L ? tril(R2) : triu(R2);
                    atol=tol,
                    rtol=tol,
                )
            end
        end
        if T <: Complex
            ar, br = real(α), real(β)
            for uplo in (:L, :U), tr in (:N, :C)
                AA = tr === :N ? As : transpose(As)
                C0 = rand(T, 6, 6)
                R = tr === :N ? ar * AA * AA' + br * C0 : ar * AA' * AA + br * C0
                for i in 1:6
                    R[i, i] = complex(real(R[i, i]))
                end
                for nt in (1, 4)
                    C = copy(C0)
                    herk!(C, AA, ar, br; uplo=uplo, trans=tr, threads=nt)
                    @test isapprox(
                        uplo === :L ? tril(C) : triu(C),
                        uplo === :L ? tril(R) : triu(R);
                        atol=tol,
                        rtol=tol,
                    )
                    rC = rm(copy(C0))
                    herk!(rC, AA, ar, br; uplo=uplo, trans=tr, threads=nt)
                    got = Matrix(rC)
                    @test isapprox(
                        uplo === :L ? tril(got) : triu(got),
                        uplo === :L ? tril(R) : triu(R);
                        atol=tol,
                        rtol=tol,
                    )
                end
                P = rand(T, 6, 6)
                Cwrap = transpose(P)
                copyto!(Cwrap, C0)
                herk!(Cwrap, AA, ar, br; uplo=uplo, trans=tr)
                got = Matrix(Cwrap)
                @test isapprox(
                    uplo === :L ? tril(got) : triu(got),
                    uplo === :L ? tril(R) : triu(R);
                    atol=tol,
                    rtol=tol,
                )
            end
            Bs = rand(T, 6, 4)
            for uplo in (:L, :U), tr in (:N, :C)
                AA = tr === :N ? As : transpose(As)
                BB = tr === :N ? Bs : transpose(Bs)
                C0 = rand(T, 6, 6)
                R = if tr === :N
                    α * AA * BB' + conj(α) * BB * AA' + br * C0
                else
                    α * AA' * BB + conj(α) * BB' * AA + br * C0
                end
                for i in 1:6
                    R[i, i] = complex(real(R[i, i]))
                end
                for nt in (1, 4)
                    C = copy(C0)
                    her2k!(C, AA, BB, α, br; uplo=uplo, trans=tr, threads=nt)
                    @test isapprox(
                        uplo === :L ? tril(C) : triu(C),
                        uplo === :L ? tril(R) : triu(R);
                        atol=tol,
                        rtol=tol,
                    )
                    rC = rm(copy(C0))
                    her2k!(rC, AA, BB, α, br; uplo=uplo, trans=tr, threads=nt)
                    got = Matrix(rC)
                    @test isapprox(
                        uplo === :L ? tril(got) : triu(got),
                        uplo === :L ? tril(R) : triu(R);
                        atol=tol,
                        rtol=tol,
                    )
                end
            end
        end
        Bs = rand(T, 6, 4)
        for uplo in (:L, :U), tr in (:N, :T)
            AA = tr === :N ? As : transpose(As)
            BB = tr === :N ? Bs : transpose(Bs)
            C0 = rand(T, 6, 6)
            R = if tr === :N
                α * (AA * transpose(BB) + BB * transpose(AA)) + β * C0
            else
                α * (transpose(AA) * BB + transpose(BB) * AA) + β * C0
            end
            C = copy(C0)
            syr2k!(C, AA, BB, α, β; uplo=uplo, trans=tr, threads=4)
            @test isapprox(
                uplo === :L ? tril(C) : triu(C),
                uplo === :L ? tril(R) : triu(R);
                atol=tol,
                rtol=tol,
            )
        end
        # non-mutating wrappers return full symmetric/Hermitian matrices
        AA = rand(T, 5, 4)
        @test isapprox(syrk(AA, α; uplo=:L), α * AA * transpose(AA); atol=tol, rtol=tol)
        @test isapprox(
            syrk(AA, α; uplo=:U, trans=:T), α * transpose(AA) * AA; atol=tol, rtol=tol
        )
        if T <: Complex
            ar = real(α)
            @test isapprox(herk(AA, ar; uplo=:L), ar * AA * AA'; atol=tol, rtol=tol)
            @test isapprox(
                herk(AA, ar; uplo=:U, trans=:C), ar * AA' * AA; atol=tol, rtol=tol
            )
        end
        Bs2 = rand(T, 5, 4)
        @test isapprox(
            syr2k(AA, Bs2, α; uplo=:L),
            α * (AA * transpose(Bs2) + Bs2 * transpose(AA));
            atol=tol,
            rtol=tol,
        )
        if T <: Complex
            Bc = rand(T, 5, 4)
            @test isapprox(
                her2k(AA, Bc, α; uplo=:L),
                α * AA * Bc' + conj(α) * Bc * AA';
                atol=tol,
                rtol=tol,
            )
        end
    end
    # k=0 / alpha=0 scaling keeps the other triangle untouched
    C = [1.0 -7.0; 2.0 3.0]
    syrk!(C, zeros(2, 0), 2.0, 3.0; uplo=:L)
    @test C == [3.0 -7.0; 6.0 9.0]
    C = [NaN -7.0; NaN NaN]
    syrk!(C, zeros(2, 0), 2.0, 0.0; uplo=:L)
    @test C == [0.0 -7.0; 0.0 0.0]
    # generic eltypes and SlowMatrix fallback
    X = Rational{Int}.(rand(-3:3, 4, 3))
    Cs = slow(Rational{Int}.(rand(-2:2, 4, 4)))
    Cs0 = copy(Cs.data)
    syrk!(Cs, slow(X), Rational{Int}(1 // 2), Rational{Int}(0); uplo=:U)
    @test triu(Cs.data) == triu((1 // 2) * X * transpose(X) + 0 * Cs0)
    Xc = rand(ComplexF64, 4, 3)
    Cc = slow(zeros(ComplexF64, 4, 4))
    herk!(Cc, slow(Xc), 1.0, 0.0; uplo=:L)
    @test tril(Cc.data) ≈ tril(Xc * Xc')
    # validation
    @test_throws DimensionMismatch syrk!(zeros(3, 4), rand(3, 4))
    @test_throws DimensionMismatch syrk!(zeros(3, 3), rand(2, 4))
    @test_throws DimensionMismatch syr2k!(zeros(3, 3), rand(3, 4), rand(2, 4))
    @test_throws ArgumentError syrk!(zeros(3, 3), rand(3, 4), uplo=:X)
    @test_throws ArgumentError syrk!(zeros(3, 3), rand(3, 4), trans=:C)
    @test_throws ArgumentError herk!(
        zeros(ComplexF64, 3, 3), rand(ComplexF64, 3, 4), trans=:X
    )
    @test_throws ArgumentError syr2k!(zeros(3, 3), rand(3, 4), rand(3, 4), trans=:C)
    @test_throws ArgumentError her2k!(
        zeros(ComplexF64, 3, 3), rand(ComplexF64, 3, 4), rand(ComplexF64, 3, 4), trans=:X
    )
    @test_throws ArgumentError syrk!(zeros(3, 3), rand(3, 4); threads=0)
    @test_throws ArgumentError syrk!(
        zeros(3, 3), rand(3, 4); threads=2, ws=Jabr.JuliaBlas3.Workspace(Float64, 1)
    )
end

@testset "SYMM/HEMM sugar" begin
    for T in (Float64, ComplexF64, Float32)
        tol = T === Float32 ? 8e-4 : 1e-8
        α = T <: Complex ? T(1.2, 0.2) : T(1.2)
        β = T <: Complex ? T(-0.3, 0.1) : T(-0.3)
        m, n = 5, 4
        for uplo in (:L, :U), side in (:L, :R)
            ad = side === :L ? m : n
            A = rand(T, ad, ad)
            B = rand(T, m, n)
            C = rand(T, m, n)
            S = sym_from_tri(A, uplo)
            R = side === :L ? α * S * B + β * C : α * B * S + β * C
            for nt in (1, 4)
                got = copy(C)
                symm!(got, A, B, α, β; side=side, uplo=uplo, threads=nt)
                @test isapprox(got, R; atol=tol, rtol=tol)
                rA = rm(A)
                rB = rm(B)
                rC = rm(copy(C))
                symm!(rC, rA, rB, α, β; side=side, uplo=uplo, threads=nt)
                @test isapprox(Matrix(rC), R; atol=tol, rtol=tol)
                # padded views
                Apad = zeros(T, ad + 2, ad + 2)
                Av = view(Apad, 2:(ad + 1), 2:(ad + 1))
                copyto!(Av, A)
                Bpad = zeros(T, m + 2, n + 2)
                Bv = view(Bpad, 2:(m + 1), 2:(n + 1))
                copyto!(Bv, B)
                Cpad = zeros(T, m + 3, n + 3)
                Cv = view(Cpad, 2:(m + 1), 2:(n + 1))
                copyto!(Cv, C)
                symm!(Cv, Av, Bv, α, β; side=side, uplo=uplo, threads=nt)
                @test isapprox(Matrix(Cv), R; atol=tol, rtol=tol)
            end
            if T <: Complex
                H = herm_from_tri(A, uplo)
                Rh = side === :L ? α * H * B + β * C : α * B * H + β * C
                got = copy(C)
                hemm!(got, A, B, α, β; side=side, uplo=uplo, threads=4)
                @test isapprox(got, Rh; atol=tol, rtol=tol)
                rC = rm(copy(C))
                hemm!(rC, rm(A), rm(B), α, β; side=side, uplo=uplo)
                @test isapprox(Matrix(rC), Rh; atol=tol, rtol=tol)
            end
            @test isapprox(
                symm(A, B, α; side=side, uplo=uplo),
                side === :L ? α * S * B : α * B * S;
                atol=tol,
                rtol=tol,
            )
            if T <: Complex
                @test isapprox(
                    hemm(A, B, α; side=side, uplo=uplo),
                    side === :L ? α * H * B : α * B * H;
                    atol=tol,
                    rtol=tol,
                )
            end
        end
        # alpha = 0 scales C by beta
        A = rand(T, 3, 3)
        B = rand(T, 3, 2)
        C = rand(T, 3, 2)
        C0 = copy(C)
        symm!(C, A, B, zero(T), T(2); side=:L, uplo=:L)
        @test C == 2 * C0
        # fallback for generic matrix types and generic eltype
        S = Rational{Int}.(rand(-3:3, 3, 3))
        Bq = Rational{Int}.(rand(-3:3, 3, 2))
        Cq = slow(Rational{Int}.(rand(-2:2, 3, 2)))
        Cq0 = copy(Cq.data)
        symm!(Cq, slow(S), slow(Bq), Rational{Int}(1 // 2), Rational{Int}(-1 // 4); uplo=:L)
        @test Cq.data == (1 // 2) * sym_from_tri(S, :L) * Bq + (-1 // 4) * Cq0
    end
    # validation
    @test_throws DimensionMismatch symm!(zeros(2, 2), rand(3, 3), rand(2, 2))
    @test_throws DimensionMismatch symm!(zeros(2, 2), rand(2, 2), rand(2, 3))
    @test_throws ArgumentError symm!(zeros(2, 2), rand(2, 2), rand(2, 2), side=:X)
    @test_throws ArgumentError symm!(zeros(2, 2), rand(2, 2), rand(2, 2), uplo=:X)
    @test_throws ArgumentError hemm!(zeros(2, 2), rand(2, 2), rand(2, 2); threads=0)
end

@testset "TRMM/TRSM sugar" begin
    for T in (Float64, ComplexF64, Float32)
        tol = T === Float32 ? 2e-3 : 1e-7
        α = T <: Complex ? T(1.2, 0.2) : T(1.2)
        m, n = 6, 4
        for side in (:L, :R), uplo in (:L, :U), tr in (:N, :T, :C), diag in (:N, :U)
            ad = side === :L ? m : n
            A = rand(T, ad, ad)
            for i in 1:ad
                A[i, i] += 4
            end
            X0 = rand(T, m, n)
            Tmat = tri_dense(A, uplo, tr, diag)
            for nt in (1, 4)
                X = copy(X0)
                trmm!(A, X, α; side=side, uplo=uplo, transa=tr, diag=diag, threads=nt)
                R = side === :L ? α * Tmat * X0 : α * X0 * Tmat
                @test isapprox(X, R; atol=tol, rtol=tol)
                rA = rm(A)
                rX = rm(X0)
                trmm!(rA, rX, α; side=side, uplo=uplo, transa=tr, diag=diag, threads=nt)
                @test isapprox(Matrix(rX), R; atol=tol, rtol=tol)
                X = copy(X0)
                trsm!(A, X, α; side=side, uplo=uplo, transa=tr, diag=diag, threads=nt)
                resid = side === :L ? Tmat * X - α * X0 : X * Tmat - α * X0
                @test isapprox(resid, zeros(T, m, n); atol=tol, rtol=tol)
                rX2 = rm(X0)
                trsm!(rA, rX2, α; side=side, uplo=uplo, transa=tr, diag=diag, threads=nt)
                resid2 =
                    side === :L ? Tmat * Matrix(rX2) - α * X0 : Matrix(rX2) * Tmat - α * X0
                @test isapprox(resid2, zeros(T, m, n); atol=tol, rtol=tol)
            end
            # padded A and X views
            Apad = zeros(T, ad + 2, ad + 2)
            Av = view(Apad, 2:(ad + 1), 2:(ad + 1))
            copyto!(Av, A)
            Xpad = zeros(T, m + 2, n + 2)
            Xv = view(Xpad, 2:(m + 1), 2:(n + 1))
            copyto!(Xv, X0)
            trmm!(Av, Xv, α; side=side, uplo=uplo, transa=tr, diag=diag)
            R = side === :L ? α * Tmat * X0 : α * X0 * Tmat
            @test isapprox(Matrix(Xv), R; atol=tol, rtol=tol)
            copyto!(Xv, X0)
            trsm!(Av, Xv, α; side=side, uplo=uplo, transa=tr, diag=diag)
            resid = side === :L ? Tmat * Matrix(Xv) - α * X0 : Matrix(Xv) * Tmat - α * X0
            @test isapprox(resid, zeros(T, m, n); atol=tol, rtol=tol)
            # triangular wrappers and transposed/adjoint wrapper combinations
            L = rand(T, ad, ad)
            for i in 1:ad
                L[i, i] += 4
            end
            X = copy(X0)
            trsm!(LowerTriangular(L), X, α; side=side, transa=:N, diag=:N)
            Lmat = tri_dense(L, :L, :N, :N)
            resid = side === :L ? Lmat * X - α * X0 : X * Lmat - α * X0
            @test isapprox(resid, zeros(T, m, n); atol=tol, rtol=tol)
            U = triu(L)
            X = copy(X0)
            trmm!(UpperTriangular(U), X, α; side=side, transa=:N, diag=:N)
            Umat = tri_dense(U, :U, :N, :N)
            @test isapprox(
                X, side === :L ? α * Umat * X0 : α * X0 * Umat; atol=tol, rtol=tol
            )
            X = copy(X0)
            trsm!(transpose(LowerTriangular(L)), X, α; side=side, transa=:N, diag=:N)
            LmatT = tri_dense(L, :L, :T, :N)
            resid = side === :L ? LmatT * X - α * X0 : X * LmatT - α * X0
            @test isapprox(resid, zeros(T, m, n); atol=tol, rtol=tol)
            if T <: Complex
                X = copy(X0)
                trsm!(adjoint(LowerTriangular(L)), X, α; side=side, transa=:N, diag=:N)
                LmatC = tri_dense(L, :L, :C, :N)
                resid = side === :L ? LmatC * X - α * X0 : X * LmatC - α * X0
                @test isapprox(resid, zeros(T, m, n); atol=tol, rtol=tol)
            end
        end
        # alpha = 0 clears X; non-mutating wrappers; generic fallback
        A = Matrix(tril(rand(T, 4, 4)))
        for i in 1:4
            A[i, i] += 4
        end
        X = fill(T(NaN), 4, 3)
        trmm!(A, X, zero(T); uplo=:L)
        @test all(iszero, X)
        X = fill(T(NaN), 4, 3)
        trsm!(A, X, zero(T); uplo=:L)
        @test all(iszero, X)
        X0 = rand(T, 4, 3)
        @test isapprox(trmm(A, X0, α; uplo=:L), α * A * X0; atol=tol, rtol=tol)
        Y = trsm(A, X0, α; uplo=:L)
        @test isapprox(A * Y, α * X0; atol=tol, rtol=tol)
        # SlowMatrix fallback
        Ls = Matrix{Rational{Int}}(tril(rand(-3:3, 3, 3)))
        for i in 1:3
            Ls[i, i] += 4
        end
        Xs = slow(Matrix{Rational{Int}}(rand(-2:2, 3, 2)))
        Xs0 = copy(Xs.data)
        trmm!(slow(Ls), Xs, Rational{Int}(1 // 2); side=:L, uplo=:L, diag=:N)
        @test Xs.data == (1 // 2) * Ls * Xs0
        Xs2 = slow(Matrix{Rational{Int}}(Xs0))
        trsm!(slow(Ls), Xs2, Rational{Int}(1 // 2); side=:L, uplo=:L, diag=:N)
        @test Ls * Xs2.data == (1 // 2) * Xs0
    end
    # validation
    @test_throws DimensionMismatch trsm!(rand(2, 2), rand(3, 2))
    @test_throws DimensionMismatch trmm!(rand(2, 2), rand(2, 3); side=:R)
    @test_throws ArgumentError trsm!(rand(2, 2), rand(2, 2), side=:X)
    @test_throws ArgumentError trsm!(rand(2, 2), rand(2, 2), uplo=:X)
    @test_throws ArgumentError trsm!(rand(2, 2), rand(2, 2), transa=:X)
    @test_throws ArgumentError trsm!(rand(2, 2), rand(2, 2), diag=:X)
    @test_throws ArgumentError trsm!(rand(2, 2), rand(2, 2); threads=0)
    @test_throws ArgumentError trsm!(
        rand(2, 2), rand(2, 2); threads=2, ws=Jabr.JuliaBlas3.Workspace(Float64, 1)
    )
end

@testset "Complex TRSM with tiny/huge diagonals" begin
    # |d|^2 under/overflows here; the diagonal reciprocal must be scaled
    # (Smith's method) so the solve scales exactly like the unscaled one.
    fams = Any[(Jabr.Julia, Jabr.JuliaBlas3)]
    (Jabr.Zig.isavailable(ComplexF64) && Jabr.Zig.isavailable(ComplexF32)) &&
        push!(fams, (Jabr.Zig, Jabr.Zig))
    for (fam, K) in fams, T in (ComplexF64, ComplexF32), m in (7, 33, 150), n in (3, 40)
        s = T === ComplexF64 ? 2.0^-700 : 2.0f0^-80
        # Real- and imaginary-dominant diagonals take the two branches of
        # Smith's method.
        for side in ('L', 'R'),
            uplo in ('L', 'U'), tr in ('N', 'C'), nt in (1, 4),
            dg in (4, 4im)

            ad = side == 'L' ? m : n
            A = rand(T, ad, ad) + dg * I
            X0 = rand(T, m, n)
            Xr = fam.ColMajorMatrix(copy(X0))
            K.trsm!(
                K.Workspace(T, nt),
                fam.ColMajorMatrix(copy(A)),
                Xr;
                side,
                uplo,
                transa=tr,
                threads=nt,
            )
            for sc in (s, inv(s))
                Xs = fam.ColMajorMatrix(X0 .* sc)
                K.trsm!(
                    K.Workspace(T, nt),
                    fam.ColMajorMatrix(A .* sc),
                    Xs;
                    side,
                    uplo,
                    transa=tr,
                    threads=nt,
                )
                @test isapprox(Matrix(Xs), Matrix(Xr); rtol=sqrt(eps(real(T))))
            end
        end
    end
end

@testset "Sugar API matches low-level kernels" begin
    for T in (Float64, ComplexF64)
        tol = 1e-9
        α = T <: Complex ? T(1.2, -0.3) : T(1.2)
        β = T <: Complex ? T(-0.4, 0.2) : T(-0.3)
        ws = Jabr.JuliaBlas3.Workspace(T, 4)
        m, n, k = 5, 4, 3
        A = rand(T, m, k)
        B = rand(T, k, n)
        C0 = rand(T, m, n)
        # GEMM NN
        rA = rm(A)
        rB = rm(B)
        rC = rm(copy(C0))
        lowC = copy(parent(rC))
        Jabr.JuliaBlas3.gemm!(
            ws,
            lowC,
            n,
            parent(rA),
            k,
            parent(rB),
            n,
            m,
            n,
            k,
            α,
            β;
            transa='N',
            transb='N',
            threads=1,
        )
        gemm!(rC, rA, rB, α, β; threads=1)
        @test isapprox(parent(rC), lowC; atol=tol, rtol=tol)
        # GEMM NT
        Bt = rand(T, n, k)
        rBt = rm(Bt)
        rC2 = rm(copy(C0))
        lowC2 = copy(parent(rC2))
        Jabr.JuliaBlas3.gemm!(
            ws,
            lowC2,
            n,
            parent(rA),
            k,
            parent(rBt),
            k,
            m,
            n,
            k,
            α,
            β;
            transa='N',
            transb='T',
            threads=1,
        )
        gemm!(rC2, rA, transpose(rBt), α, β; threads=1)
        @test isapprox(parent(rC2), lowC2; atol=tol, rtol=tol)
        # SYRK lower/upper normal/transposed
        for uplo in (:L, :U), tr in (:N, :T)
            rows, cols = tr === :N ? (n, k) : (k, n)
            As = rand(T, rows, cols)
            rAs = rm(As)
            S0 = rand(T, n, n)
            rS = rm(copy(S0))
            lowS = copy(parent(rS))
            Jabr.JuliaBlas3.syrk!(
                ws,
                lowS,
                n,
                parent(rAs),
                cols,
                n,
                k,
                α,
                β;
                uplo=uplo === :L ? 'L' : 'U',
                trans=tr === :N ? 'N' : 'T',
                threads=1,
            )
            syrk!(rS, rAs, α, β; uplo=uplo, trans=tr, threads=1)
            @test isapprox(parent(rS), lowS; atol=tol, rtol=tol)
        end
        # TRMM/TRSM lower single-threaded on row-major wrappers
        L = Matrix(tril(rand(T, n, n)))
        for i in 1:n
            L[i, i] += 4
        end
        rL = rm(L)
        X0 = rand(T, n, 2)
        rX = rm(copy(X0))
        lowX = copy(parent(rX))
        Jabr.JuliaBlas3.trsm!(
            ws,
            parent(rL),
            n,
            lowX,
            2,
            n,
            2,
            α;
            side='L',
            uplo='L',
            transa='N',
            diag='N',
            threads=1,
        )
        trsm!(rL, rX, α; side=:L, uplo=:L, transa=:N, diag=:N, threads=1)
        @test isapprox(parent(rX), lowX; atol=tol, rtol=tol)
        rX2 = rm(copy(X0))
        lowX2 = copy(parent(rX2))
        Jabr.JuliaBlas3.trmm!(
            ws,
            parent(rL),
            n,
            lowX2,
            2,
            n,
            2,
            α;
            side='L',
            uplo='L',
            transa='N',
            diag='N',
            threads=1,
        )
        trmm!(rL, rX2, α; side=:L, uplo=:L, transa=:N, diag=:N, threads=1)
        @test isapprox(parent(rX2), lowX2; atol=tol, rtol=tol)
    end
end

@testset "Default workspace cache and task safety" begin
    A = rand(20, 15)
    B = rand(15, 12)
    C = rand(20, 12)
    for nt in (1, 4)
        got = copy(C)
        gemm!(got, A, B, 1.1, 0.3; threads=nt)
        @test got ≈ 1.1 * A * B + 0.3 * C
    end
    key = (:jabr_workspace, Float64)
    storage = task_local_storage()
    delete!(storage, key)
    get!(storage, key, nothing)
    C1 = copy(C)
    gemm!(C1, A, B; threads=1)
    ws1 = storage[key]
    @test ws1 isa Jabr.JuliaBlas3.Workspace{Float64}
    @test ws1.max_threads == 1
    gemm!(C1, A, B; threads=1)
    @test storage[key] === ws1
    gemm!(C1, A, B; threads=4)
    ws4 = storage[key]
    @test ws4.max_threads == 4 && ws4 !== ws1
    gemm!(C1, A, B; threads=2)
    @test storage[key] === ws4
    # per-eltype caches are independent
    Af = rand(Float32, 6, 5)
    Bf = rand(Float32, 5, 4)
    Cf = zeros(Float32, 6, 4)
    keyf = (:jabr_workspace, Float32)
    delete!(storage, keyf)
    gemm!(Cf, Af, Bf; threads=1)
    @test haskey(storage, keyf)
    @test storage[keyf] isa Jabr.JuliaBlas3.Workspace{Float32}
    @test storage[keyf].max_threads == 1
    # task-local workspaces are safe under Threads.@spawn
    ok = Channel{Bool}(16)
    for _ in 1:8
        Threads.@spawn begin
            X = rand(Float64, 32, 16)
            Y = rand(Float64, 16, 20)
            Z = rand(Float64, 32, 20)
            Z0 = copy(Z)
            gemm!(Z, X, Y, 1.2, -0.4; threads=2)
            put!(ok, isapprox(Z, 1.2 * X * Y - 0.4 * Z0; atol=1e-9, rtol=1e-9))
        end
    end
    for _ in 1:8
        @test take!(ok)
    end
end

@testset "Review round 5: aliasing and Zig-view destinations" begin
    # `conjview` shares its parent's storage: `mul!` must see the alias (#124).
    C = ComplexF64[1 + im 2; 3 4 - im]
    @test Base.mightalias(C, Jabr.conjview(C))
    @test_throws ArgumentError Jabr.mul!(C, Jabr.conjview(C), ones(ComplexF64, 2, 2))
    @test C == ComplexF64[1 + im 2; 3 4 - im]
    if Jabr.Zig.isavailable(Float64)
        # A non-strided view of a Zig matrix as `mul!` destination runs on
        # Jabr (which throws: no Zig kernel takes it), not LinearAlgebra's
        # generic code (#67); a contiguous view still takes the Zig kernel.
        A = Jabr.Zig.ColMajorMatrix([1.0 2; 3 4])
        B = Jabr.Zig.ColMajorMatrix([5.0 6; 7 8])
        Z = Jabr.Zig.ColMajorMatrix(zeros(2, 2))
        @test_throws ArgumentError mul!(view(Z, [2, 1], :), A, B)
        @test_throws ArgumentError mul!(view(Z, [2, 1], :), A, B, 1.0, 0.0)
        @test iszero(Matrix(Z))
        mul!(view(Z, 1:2, :), A, B)
        @test Matrix(Z) == [1.0 2; 3 4] * [5.0 6; 7 8]
    end
end
