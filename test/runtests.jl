using Test
using LinearAlgebra
using Random
using SparseArrays
using AlJabr

const AJ = AlJabr

Random.seed!(1234)

# ---------------------------------------------------------------------------
# Test-matrix generators
# ---------------------------------------------------------------------------

function rand_spd(n, dens)
    M = zeros(n, n)
    for i in 1:n, j in 1:i
        if i == j || rand() < dens
            M[i, j] = randn()
        end
    end
    M = M + M' - Diagonal(diag(M))
    for i in 1:n
        M[i, i] = sum(abs, M[i, :]) + n
    end
    return M
end

function banded_spd(n, bw)
    M = zeros(n, n)
    for i in 1:n
        M[i, i] = 2.0 * bw + 1
        for d in 1:min(bw, n - i)
            M[i + d, i] = 0.5
        end
    end
    return M + M' - Diagonal(diag(M))
end

function laplacian2d(k)
    n = k * k
    M = zeros(n, n)
    idx(i, j) = (i - 1) * k + j
    for i in 1:k, j in 1:k
        c = idx(i, j)
        M[c, c] = 4
        i > 1 && (M[c, idx(i - 1, j)] = -1)
        i < k && (M[c, idx(i + 1, j)] = -1)
        j > 1 && (M[c, idx(i, j - 1)] = -1)
        j < k && (M[c, idx(i, j + 1)] = -1)
    end
    return M
end

function block_spd(nblocks, bs)
    n = nblocks * bs
    M = zeros(n, n)
    for b in 1:nblocks
        r = (b - 1) * bs .+ (1:bs)
        B = randn(bs, bs)
        M[r, r] = B * B' + bs * I
    end
    return M
end

function arrowhead(n, dens)
    M = zeros(n, n)
    M[n, n] = n
    for i in 1:(n - 1)
        M[i, i] = 2.0
        if rand() < dens
            M[i, n] = randn()
        end
    end
    return M + M' - Diagonal(diag(M)) + n * I
end

function rand_hpd(n, dens)
    M = zeros(ComplexF64, n, n)
    for i in 1:n, j in 1:i
        if i == j
            M[i, j] = rand()
        elseif rand() < dens
            M[i, j] = randn() + im * randn()
        end
    end
    M = M + M' - Diagonal(diag(M))
    for i in 1:n
        M[i, i] = sum(abs, M[i, :]) + n
    end
    return M
end

function rand_hindef(n, dens)
    M = zeros(ComplexF64, n, n)
    for i in 1:n, j in 1:i
        if i == j
            M[i, j] = randn()
        elseif rand() < dens
            M[i, j] = randn() + im * randn()
        end
    end
    M = M + M' - Diagonal(diag(M))
    for i in 1:n
        M[i, i] = sum(abs, M[i, :]) + n
    end
    return M
end

function quasidef(n, dens=1.0)
    m = n ÷ 2
    E = zeros(m, m)
    for i in 1:m, j in 1:i
        (i == j || rand() < dens) && (E[i, j] = randn())
    end
    E = E + E' - Diagonal(diag(E))
    for i in 1:m
        E[i, i] = sum(abs, E[i, :]) + 1.0
    end
    Fb = zeros(n - m, n - m)
    for i in 1:(n - m), j in 1:i
        (i == j || rand() < dens) && (Fb[i, j] = randn())
    end
    Fb = Fb + Fb' - Diagonal(diag(Fb))
    for i in 1:(n - m)
        Fb[i, i] = sum(abs, Fb[i, :]) + 1.0
    end
    A12 = zeros(m, n - m)
    for i in 1:m, j in 1:(n - m)
        rand() < dens && (A12[i, j] = 0.5 * randn())
    end
    return [E A12; A12' -Fb]
end

function rand_perm(n, seed)
    rng = MersenneTwister(seed)
    p = randperm(rng, n)
    p == collect(1:n) && (p = circshift(p, 1))
    return p
end

# Same sparsity pattern as `A`, fresh values; diagonal made SPD.
function same_pattern_spd(A::AbstractMatrix)
    n = size(A, 1)
    A2 = zeros(Float64, n, n)
    for i in 1:n, j in 1:n
        if !iszero(A[i, j])
            A2[i, j] = randn()
        end
    end
    A2 = A2 + A2' - Diagonal(diag(A2))
    for i in 1:n
        A2[i, i] = sum(abs, A2[i, :]) + n
    end
    return A2
end

check_chol(A, F; atol=1e-8) = begin
    p = AJ.perm(F)
    L = Matrix(F)
    norm(Matrix(A)[p, p] - L * L') / norm(Matrix(A)) < atol
end

check_ldlt(A, F; atol=1e-8) = begin
    p = AJ.perm(F)
    norm(Matrix(A)[p, p] - Matrix(F)) / norm(Matrix(A)) < atol
end

relres(A, x, b) = norm(A * x - b) / max(norm(b), eps())

# ---------------------------------------------------------------------------
# SparseMatrixCSC core
# ---------------------------------------------------------------------------

@testset "SparseMatrixCSC core" begin
    A = [4.0 -1 0 0; -1 4 -1 0; 0 -1 4 -1; 0 0 -1 4]
    S = AJ.SparseMatrixCSC(A)
    @test S isa AbstractMatrix{Float64}
    @test size(S) == (4, 4)
    @test size(S, 1) == 4 && size(S, 2) == 4 && size(S, 3) == 1
    @test eltype(S) == Float64
    @test AJ.nnz(S) == count(!iszero, A)
    @test !isempty(summary(S)) && !isempty(sprint(show, S))
    @test Matrix(S) == A
    @test Array(S) == A

    # COO constructor sums duplicates and drops exact zeros.
    D = AJ.SparseMatrixCSC([1, 1, 2], [1, 1, 2], [1.0, 2.0, 3.0], 2, 2)
    @test Matrix(D) == [3.0 0.0; 0.0 3.0]
    Z = AJ.SparseMatrixCSC([1, 2], [1, 1], [0.0, 0.0], 2, 2)
    @test AJ.nnz(Z) == 0

    # Sorted-per-column invariant after unsorted COO input.
    U = AJ.SparseMatrixCSC([3, 1, 2], [1, 1, 1], [1.0, 2.0, 3.0], 3, 1)
    @test U.rowval == [1, 2, 3]
    @test Matrix(U) == reshape([2.0, 3.0, 1.0], 3, 1)

    # Element access including structural zeros and views.
    @test S[1, 1] == 4.0
    @test S[1, 2] == -1.0
    @test S[1, 3] == 0.0
    @test S[4, 4] == 4.0
    @test S[:, 2] == A[:, 2]
    @test S[2, :] == A[2, :]
    @test Matrix(S[[1, 2], [3, 4]]) == A[[1, 2], [3, 4]]
    @test Matrix(S[[1, 2], [1, 2]]) == A[[1, 2], [1, 2]]
    @test Matrix(S[[1, 2], [3, 4]]) isa Matrix{Float64}

    # Transpose/adjoint, triangles, norm, arithmetic, predicates.
    @test Matrix(transpose(S)) == transpose(A)
    @test Matrix(adjoint(S)) == A'
    Sc = AJ.SparseMatrixCSC([2.0+im 1.0-im; 0.0 3.0+2im])
    @test Matrix(adjoint(Sc)) == Matrix(Sc)'
    @test Matrix(transpose(Sc)) == transpose(Matrix(Sc))
    @test Matrix(tril(S)) == tril(A)
    @test Matrix(tril(S, 1)) == tril(A, 1)
    @test Matrix(triu(S)) == triu(A)
    @test Matrix(triu(S, -1)) == triu(A, -1)
    @test norm(S) ≈ norm(A)
    @test norm(S, 1) ≈ norm(A, 1)
    @test norm(S, Inf) ≈ norm(A, Inf)
    @test_throws ArgumentError norm(S, 3)
    x = randn(4)
    @test S * x ≈ A * x
    @test S * x ≈ Matrix(S) * x
    @test (S + S) == AJ.SparseMatrixCSC(2 .* A)
    @test (S - S) == AJ.SparseMatrixCSC(zeros(4, 4))
    @test Matrix(-S) == -A
    @test Matrix(2.5 * S) == 2.5 .* A
    @test Matrix(S * 2.5) == 2.5 .* A
    @test istril(tril(S)) && istriu(triu(S))
    @test !istril(S) && !istriu(S)
    @test issymmetric(AJ.SparseMatrixCSC(rand_spd(8, 0.2)))
    @test ishermitian(AJ.SparseMatrixCSC(rand_hpd(8, 0.2)))
    @test !issymmetric(AJ.SparseMatrixCSC(randn(5, 5)))
    @test copy(S) == S
    @test_throws DimensionMismatch S + AJ.SparseMatrixCSC(randn(3, 3))
    @test_throws DimensionMismatch S * randn(3)
end

# ---------------------------------------------------------------------------
# Elimination tree and symbolic analysis
# ---------------------------------------------------------------------------

@testset "Symbolic analysis" begin
    for n in (5, 30, 80)
        A = rand_spd(n, 0.1)
        S = AJ.SparseMatrixCSC(A)
        sym = AJ.symbolic(S)
        @test sym.n == n
        @test sym.parent == begin
            p = zeros(Int, n)
            for j in 1:n
                for q in sym.Lp[j]:(sym.Lp[j + 1] - 1)
                    i = sym.Li[q]
                    if i > j
                        p[j] = i
                        break
                    end
                end
            end
            p
        end
        @test sym.colcount == [sym.Lp[j + 1] - sym.Lp[j] for j in 1:n]
        @test length(sym.Li) == sum(sym.colcount)
        @test AJ._sym_fill_count(S) == length(sym.Li)
        @test sym.super_first[1] == 1
        @test sym.super_last[end] == n
        for j in 1:n
            @test sym.col2super[j] in 1:length(sym.super_first)
        end
        @test sym.fund_first[1] == 1 && sym.fund_last[end] == n

        # Elimination tree postorder places children before parents.
        pos = invperm(sym.post)
        for j in 1:n
            p = sym.parent[j]
            p == 0 || @test pos[j] < pos[p]
        end
    end

    # Empty and diagonal matrices.
    S0 = AJ.SparseMatrixCSC(zeros(0, 0))
    sym0 = AJ.symbolic(S0)
    @test sym0.n == 0 && isempty(sym0.Li)
    Sd = AJ.SparseMatrixCSC(Matrix(4.0 * I, 6, 6))
    symd = AJ.symbolic(Sd; supernode_min=0)
    @test symd.colcount == ones(Int, 6)
    @test length(symd.super_first) == 6
    @test_throws DimensionMismatch AJ.symbolic(AJ.SparseMatrixCSC(randn(3, 4)))

    # Relaxed supernodes and amalgamation knobs are accepted.
    S = AJ.SparseMatrixCSC(laplacian2d(5))
    sym_r = AJ.symbolic(S; supernode_min=4, relax=true, relax_fill=0.5)
    @test sym_r.super_last[end] == 25
    @test sym_r.colcount == AJ.symbolic(S).colcount
end

# ---------------------------------------------------------------------------
# Orderings (AMD, natural, explicit custom permutations)
# ---------------------------------------------------------------------------

@testset "Orderings and custom permutations" begin
    S = AJ.SparseMatrixCSC(laplacian2d(8))
    n = size(S, 1)
    p = AJ.amd(S)
    @test isperm(p) && length(p) == n
    @test AJ._fill_of(n, S.colptr, S.rowval, p) <=
        AJ._fill_of(n, S.colptr, S.rowval, collect(1:n))

    # AMD variants and keyword paths.
    @test isperm(AJ.amd(S; variant=:classic))
    @test isperm(AJ.amd(S; variant=:hybrid, parallel=:auto))
    @test isperm(AJ.amd(S; aggressive=false))
    @test isperm(AJ.amd(S; dense=0.0))
    @test isperm(AJ.amd(S; dense=-1.0))
    @test isperm(AJ.amd(AJ.SparseMatrixCSC(arrowhead(40, 0.5))))
    @test_throws DimensionMismatch AJ.amd(S; degrees=fill(0, n - 1))
    @test_throws ArgumentError AJ.amd(S; variant=:bogus)
    @test isempty(AJ.amd(AJ.SparseMatrixCSC(zeros(0, 0))))

    # Banded/well-ordered matrices keep the natural order; irregular patterns use AMD.
    @test AJ.perm(AJ.cholesky(AJ.SparseMatrixCSC(banded_spd(30, 2)); method=:simplicial)) ==
        collect(1:30)
    S_rand = AJ.SparseMatrixCSC(rand_spd(40, 0.12))
    p_rand = AJ.amd(S_rand)
    @test AJ.perm(AJ.cholesky(S_rand; method=:simplicial)) == p_rand
    @test AJ.perm(AJ.cholesky(S_rand; method=:simplicial, ordering=:natural)) ==
        collect(1:size(S_rand, 1))
    @test AJ.perm(AJ.cholesky(S_rand; method=:simplicial, ordering=:auto)) ==
        AJ.perm(AJ.cholesky(S_rand; method=:simplicial, ordering=:amd))

    # Explicit permutation forms and precedence.
    q = rand_perm(n, 11)
    @test AJ.perm(AJ.cholesky(S; perm=q)) == q
    @test AJ.perm(AJ.cholesky(S; ordering=q)) == q
    @test AJ.perm(AJ.cholesky(S; ordering=:user, perm=q)) == q
    @test AJ.perm(AJ.cholesky(S; ordering=:custom, perm=q)) == q
    @test AJ.perm(AJ.cholesky(S; ordering=:perm, perm=q)) == q
    @test AJ.perm(AJ.cholesky(S; ordering=:natural, perm=q)) == q
    @test AJ.perm(AJ.cholesky(S; ordering=q, perm=copy(q))) == q

    # Invalid ordering/permutation forms throw ArgumentError.
    bad_dup = copy(q); bad_dup[2] = bad_dup[1]
    bad_range = copy(q); bad_range[3] = n + 1
    for kwargs in (
        (perm=bad_dup,), (perm=bad_range,), (perm=q[1:(end - 1)],),
        (perm=Float64.(q),), (perm=(1, 2, 3),), (ordering=:user,),
        (ordering=:custom,), (ordering=:perm,), (ordering=:bogus,),
        (ordering=1,), (ordering=q, perm=reverse(q)),
    )
        @test_throws ArgumentError AJ.cholesky(S; kwargs...)
        @test_throws ArgumentError AJ.ldlt(S; kwargs...)
        @test_throws ArgumentError AJ.analyze(S; kwargs...)
    end
    @test AJ._validate_perm(nothing, n) === nothing
    @test AJ._validate_perm(q, n) == q
    @test AJ._has_explicit_perm(q, nothing)
    @test AJ._has_explicit_perm(:amd, q)
    @test !AJ._has_explicit_perm(:amd, nothing)
end

# ---------------------------------------------------------------------------
# Cholesky
# ---------------------------------------------------------------------------

@testset "Cholesky" begin
    matrices = Any[
        ("random", rand_spd(60, 0.15)),
        ("banded", banded_spd(80, 3)),
        ("laplacian", laplacian2d(8)),
        ("block", block_spd(4, 8)),
        ("arrowhead", arrowhead(50, 0.3)),
        ("dense", rand_spd(30, 1.0)),
    ]
    for (name, A) in matrices
        S = AJ.SparseMatrixCSC(A)
        b = randn(size(A, 1))
        B = randn(size(A, 1), 3)
        for method in (:simplicial, :auto), ordering in (:amd, :natural, :auto)
            F = AJ.cholesky(S; method=method, ordering=ordering)
            @test F isa AJ.SimplicialFactor
            @test check_chol(A, F; atol=1e-8)
            @test relres(A, F \ b, b) < 1e-8
            X = F \ B
            @test norm(A * X - B) / norm(B) < 1e-8
            x = similar(b); copyto!(x, b); ldiv!(F, x)
            @test norm(A * x - b) / norm(b) < 1e-8
            Xc = copy(B); ldiv!(F, Xc)
            @test norm(A * Xc - B) / norm(B) < 1e-8
            @test size(F) == size(A) && size(F, 1) == size(A, 1)
            @test eltype(F) == eltype(A)
            @test AJ.factor_nnz(F) > 0
            @test rank(F) == size(A, 1)
            @test AJ.condition(F) >= 1
            @test det(F) ≈ det(A) rtol = 1e-6
            @test logdet(F) ≈ log(abs(det(A))) atol = 1e-5
            l, s = logabsdet(F)
            @test isreal(s) && s ≈ 1
            @test l ≈ 2 * sum(log, diag(Matrix(F)))
        end
    end

    # Default path and dense input.
    A = rand_spd(25, 0.3)
    F = AJ.cholesky(A)
    @test check_chol(A, F)
    @test relres(A, F \ ones(25), ones(25)) < 1e-8
    b = randn(25)
    @test relres(A, AJ.cholesky(A; ordering=:natural) \ b, b) < 1e-8

    # Explicit permutation: factors A[p, p], solves A*x = b.
    S = AJ.SparseMatrixCSC(laplacian2d(6))
    n = size(S, 1)
    q = rand_perm(n, 23)
    Fq = AJ.cholesky(S; perm=q)
    @test AJ.perm(Fq) == q
    @test AJ.colperm(Fq) == q
    @test check_chol(Matrix(S), Fq)
    @test relres(Matrix(S), Fq \ ones(n), ones(n)) < 1e-8

    # Positive-definiteness check and shift regularization.
    Mindef = AJ.SparseMatrixCSC(Symmetric(begin
        M = randn(20, 20)
        M + M'
    end))
    @test_throws PosDefException AJ.cholesky(Mindef; check=true)
    Fun = AJ.cholesky(Mindef; check=false)
    @test Fun isa AJ.SimplicialFactor
    @test_throws PosDefException LinearAlgebra.cholesky(Mindef)
    @test LinearAlgebra.cholesky(Mindef; check=false) isa AJ.SimplicialFactor

    Asing = AJ.SparseMatrixCSC([1.0 -1.0; -1.0 1.0])
    @test_throws PosDefException AJ.cholesky(Asing)
    Fsh = AJ.cholesky(Asing; shift=1e-2)
    bsh = [1.0, 2.0]
    @test norm(([1.0 -1.0; -1.0 1.0] + 1e-2 * I) * (Fsh \ bsh) - bsh) < 1e-8
    @test_throws ArgumentError AJ.cholesky(Asing; shift=-1.0)

    # Incomplete threshold Cholesky.
    Fin = AJ.cholesky(AJ.SparseMatrixCSC(rand_spd(30, 0.5)); tol=0.25, method=:simplicial)
    @test Fin isa AJ.SimplicialFactor
    @test_throws ArgumentError AJ.cholesky(S; tol=-1.0)
    Atol = AJ.SparseMatrixCSC([4.0 0.01; 0.01 4.0])
    @test AJ.cholesky(Atol; tol=0.1, method=:auto) isa AJ.SimplicialFactor

    # Method/argument validation.
    @test_throws ArgumentError AJ.cholesky(S; method=:bogus)
    @test_throws ArgumentError AJ.cholesky(S; method=:dense)
    @test_throws ArgumentError AJ.cholesky(S; method=:ngpeyton)
    @test_throws ArgumentError AJ.cholesky(S; parallel=:bogus)
    @test_throws DimensionMismatch AJ.cholesky(AJ.SparseMatrixCSC(rand(3, 4)))
    @test_throws DimensionMismatch AJ.cholesky(rand(3, 4))

    # Symmetric/Hermitian wrappers and LinearAlgebra extension.
    Aspd = rand_spd(20, 0.3)
    Sspd = AJ.SparseMatrixCSC(Aspd)
    bspd = randn(20)
    @test relres(Aspd, LinearAlgebra.cholesky(Sspd) \ bspd, bspd) < 1e-8
    @test relres(Aspd, LinearAlgebra.cholesky(Symmetric(Sspd, :L)) \ bspd, bspd) < 1e-8
    @test relres(Aspd, LinearAlgebra.cholesky(Symmetric(Sspd, :U)) \ bspd, bspd) < 1e-8
    @test relres(Aspd, LinearAlgebra.cholesky(Hermitian(Sspd, :L)) \ bspd, bspd) < 1e-8
    @test relres(Aspd, AJ.cholesky(Symmetric(Sspd, :L)) \ bspd, bspd) < 1e-8
    @test relres(Aspd, AJ.cholesky(Hermitian(Sspd, :U)) \ bspd, bspd) < 1e-8
    @test relres(Aspd, AJ.cholesky(Symmetric(Matrix(Aspd), :L)) \ bspd, bspd) < 1e-8
    @test relres(Aspd, AJ.cholesky(Hermitian(ComplexF64.(Matrix(Aspd)), :L)) \ bspd, bspd) < 1e-8

    # Complex Hermitian positive-definite.
    Ah = rand_hpd(30, 0.2)
    Sh = AJ.SparseMatrixCSC(Ah)
    bh = randn(ComplexF64, 30)
    Fh = AJ.cholesky(Sh; method=:simplicial)
    @test check_chol(Ah, Fh)
    @test relres(Ah, Fh \ bh, bh) < 1e-8
    @test relres(Ah, LinearAlgebra.cholesky(Sh) \ bh, bh) < 1e-8
end

# ---------------------------------------------------------------------------
# LDLᵀ
# ---------------------------------------------------------------------------

@testset "LDLᵀ" begin
    A = quasidef(80, 0.15)
    S = AJ.SparseMatrixCSC(A)
    b = randn(80)
    for method in (:simplicial, :auto)
        F = AJ.ldlt(S; method=method)
        @test F isa AJ.LdltSimplicialFactor
        @test check_ldlt(A, F; atol=1e-8)
        @test relres(A, F \ b, b) < 1e-8
        X = F \ randn(80, 3)
        @test size(F) == (80, 80) && size(F, 1) == 80
        @test eltype(F) == Float64
        @test AJ.factor_nnz(F) > 0
        @test rank(F) == 80
        @test AJ.condition(F) > 0
        @test det(F) ≈ det(A) rtol = 1e-6
        @test logdet(F) ≈ log(abs(det(A))) atol = 1e-5
    end

    # Positive-definite matrices also work with unpivoted LDLᵀ.
    Apd = rand_spd(40, 0.3)
    Fpd = AJ.ldlt(AJ.SparseMatrixCSC(Apd))
    @test check_ldlt(Apd, Fpd)
    @test relres(Apd, Fpd \ ones(40), ones(40)) < 1e-8

    # Explicit permutation.
    n = 80
    q = rand_perm(n, 31)
    Fq = AJ.ldlt(S; perm=q)
    @test AJ.perm(Fq) == q && AJ.colperm(Fq) == q
    @test check_ldlt(A, Fq)
    @test relres(A, Fq \ b, b) < 1e-8
    @test relres(A, AJ.ldlt(S; ordering=q) \ b, b) < 1e-8

    # Complex Hermitian indefinite/quasidefinite.
    Ai = rand_hindef(30, 0.15)
    Si = AJ.SparseMatrixCSC(Ai)
    bi = randn(ComplexF64, 30)
    Fi = AJ.ldlt(Si)
    @test check_ldlt(Ai, Fi)
    @test relres(Ai, Fi \ bi, bi) < 1e-8

    # Shift and zero pivot.
    Az = AJ.SparseMatrixCSC([0.0 0.0; 0.0 4.0])
    @test_throws SingularException AJ.ldlt(Az)
    Fz = AJ.ldlt(Az; shift=1.0)
    @test Matrix(Fz) ≈ [1.0 0.0; 0.0 5.0]
    @test relres([1.0 0.0; 0.0 5.0], Fz \ [1.0, 2.0], [1.0, 2.0]) < 1e-8

    # Validation.
    @test_throws ArgumentError AJ.ldlt(S; method=:bogus)
    @test_throws ArgumentError AJ.ldlt(S; method=:dense)
    @test_throws ArgumentError AJ.ldlt(S; ordering=:bogus)
    @test_throws ArgumentError AJ.ldlt(S; perm=[1, 2, 3])
    @test_throws ArgumentError AJ.ldlt(S; parallel=:bogus)
    @test_throws DimensionMismatch AJ.ldlt(AJ.SparseMatrixCSC(randn(3, 4)))
    @test_throws DimensionMismatch AJ.ldlt(randn(3, 4))

    # LinearAlgebra extension and Symmetric/Hermitian wrappers.
    Apd2 = rand_spd(20, 0.3)
    Spd2 = AJ.SparseMatrixCSC(Apd2)
    bp = randn(20)
    @test relres(Apd2, LinearAlgebra.ldlt(Spd2) \ bp, bp) < 1e-8
    @test relres(Apd2, LinearAlgebra.ldlt(Symmetric(Spd2, :L)) \ bp, bp) < 1e-8
    @test relres(Apd2, LinearAlgebra.ldlt(Hermitian(Spd2, :U)) \ bp, bp) < 1e-8
    @test relres(Apd2, AJ.ldlt(Symmetric(Spd2, :U)) \ bp, bp) < 1e-8
    @test relres(Apd2, AJ.ldlt(Hermitian(Matrix(Apd2), :L)) \ bp, bp) < 1e-8
end

# ---------------------------------------------------------------------------
# Analysis reuse and Refactorization
# ---------------------------------------------------------------------------

@testset "Analysis reuse and Refactorization" begin
    n = 60
    A1 = rand_spd(n, 0.12)
    S1 = AJ.SparseMatrixCSC(A1)
    A2 = same_pattern_spd(A1)
    S2 = AJ.SparseMatrixCSC(A2)
    b1 = randn(n)
    b2 = randn(n)

    an = AJ.analyze(S1; ordering=:amd)
    @test AJ.perm(an) == AJ.perm(AJ.cholesky(S1))
    @test AJ.colperm(an) == AJ.perm(an)
    for method in (:simplicial, :auto)
        F1 = AJ.factorize(an, S1; method=method)
        @test check_chol(A1, F1; atol=1e-8)
        @test relres(A1, F1 \ b1, b1) < 1e-8
        F2 = AJ.factorize(an, S2; method=method)
        @test check_chol(A2, F2; atol=1e-8)
        @test relres(A2, F2 \ b2, b2) < 1e-8
    end
    L1 = AJ.ldlt(an, S1)
    L2 = AJ.ldlt(an, S2; shift=0.0)
    @test check_ldlt(A1, L1; atol=1e-8)
    @test check_ldlt(A2, L2; atol=1e-8)
    @test relres(A1, L1 \ b1, b1) < 1e-8
    @test relres(A2, AJ.ldlt(an, S2) \ b2, b2) < 1e-8

    # Method/parallel validation on analysis reuse.
    @test_throws ArgumentError AJ.factorize(an, S1; method=:bogus)
    @test_throws ArgumentError AJ.factorize(an, S1; method=:dense)
    @test_throws ArgumentError AJ.factorize(an, S1; tol=-1.0)
    @test_throws ArgumentError AJ.factorize(an, S1; parallel=:bogus)
    @test_throws ArgumentError AJ.ldlt(an, S1; method=:bogus)
    @test_throws ArgumentError AJ.ldlt(an, S1; parallel=:bogus)
    @test AJ.factorize(an, S1; tol=0.1) isa AJ.SimplicialFactor

    # A new entry outside the symbolic pattern is rejected.
    D = AJ.SparseMatrixCSC(Matrix(2.0 * I, 4, 4))
    anD = AJ.analyze(D)
    D2 = AJ.SparseMatrixCSC([2.0 1.0 0 0; 1.0 2.0 0 0; 0 0 2 0; 0 0 0 2])
    @test_throws ArgumentError AJ.factorize(anD, D2)
    @test_throws ArgumentError AJ.ldlt(anD, D2)

    # Explicit custom permutation is preserved by analyze/factorize/refactorize.
    q = rand_perm(n, 41)
    anq = AJ.analyze(S1; perm=q)
    @test AJ.perm(anq) == q
    @test AJ.perm(AJ.factorize(anq, S1)) == q
    @test AJ.perm(AJ.ldlt(anq, S1)) == q

    # Refactorization wrapper.
    for method in (:cholesky, :direct, :ldlt)
        R = AJ.Refactorization(S1; method=method)
        @test R.method === (method === :direct ? :cholesky : method)
        F1 = R(S1)
        F2 = R(S2)
        @test relres(A1, F1 \ b1, b1) < 1e-8
        @test relres(A2, F2 \ b2, b2) < 1e-8
    end
    Rq = AJ.Refactorization(S1; method=:cholesky, perm=q)
    @test AJ.perm(Rq.analysis) == q
    @test AJ.perm(Rq(S1)) == q
    @test_throws ArgumentError AJ.Refactorization(S1; method=:lu)
    @test_throws ArgumentError AJ.Refactorization(S1; method=:bogus)
end

# ---------------------------------------------------------------------------
# Type-generic scalar support
# ---------------------------------------------------------------------------

@testset "Number types" begin
    n = 30
    A = rand_spd(n, 0.12)

    A32 = Float32.(A)
    S32 = AJ.SparseMatrixCSC(A32)
    F32 = AJ.cholesky(S32)
    @test eltype(F32) == Float32
    @test check_chol(A32, F32; atol=1e-4)
    b32 = randn(Float32, n)
    @test relres(A32, F32 \ b32, b32) < 1e-3
    L32 = AJ.ldlt(S32)
    @test eltype(L32) == Float32
    @test relres(A32, L32 \ b32, b32) < 1e-3

    Ab = BigFloat.(A)
    Sb = AJ.SparseMatrixCSC(Ab)
    Fb = AJ.cholesky(Sb)
    @test eltype(Fb) == BigFloat
    @test check_chol(Ab, Fb; atol=big"1e-60")
    bb = BigFloat.(randn(n))
    @test relres(Ab, Fb \ bb, bb) < 1e-50
    Lb = AJ.ldlt(Sb)
    @test check_ldlt(Ab, Lb; atol=big"1e-60")

    # Rational arithmetic is exact for LDLᵀ (no sqrt needed).
    Random.seed!(19)
    M = rand(1:9, 10, 10)
    M = M + M' + 20 * Matrix{Int}(I, 10, 10)
    Mr = Rational{BigInt}.(M)
    Sr = AJ.SparseMatrixCSC(Mr)
    br = Rational{BigInt}.(rand(1:5, 10))
    Fr = AJ.ldlt(Sr)
    @test eltype(Fr) == Rational{BigInt}
    @test norm(Mr * (Fr \ br) - br) == 0

    # Complex Hermitian.
    Ah = rand_hpd(20, 0.2)
    Sh = AJ.SparseMatrixCSC(Ah)
    bh = randn(ComplexF64, 20)
    Fh = AJ.cholesky(Sh)
    @test check_chol(Ah, Fh)
    @test relres(Ah, Fh \ bh, bh) < 1e-8
    Lh = AJ.ldlt(Sh)
    @test check_ldlt(Ah, Lh)
    @test relres(Ah, Lh \ bh, bh) < 1e-8
end

# ---------------------------------------------------------------------------
# SparseArrays extension
# ---------------------------------------------------------------------------

@testset "SparseArrays interop" begin
    n = 50
    A = rand_spd(n, 0.12)
    SA = sparse(A)
    S = AJ.SparseMatrixCSC(SA)
    @test S isa AJ.SparseMatrixCSC{Float64}
    @test Matrix(S) == Matrix(SA)

    # Zero-copy sharing when requested on a canonical CSC.
    Scopy = AJ.SparseMatrixCSC(SA; copy=true)
    @test Scopy.colptr !== SA.colptr
    @test Scopy.rowval !== SA.rowval
    @test Scopy.nzval !== SA.nzval
    Szero = AJ.SparseMatrixCSC(SA; copy=false)
    @test Szero.colptr === SA.colptr
    @test Szero.rowval === SA.rowval
    @test Szero.nzval === SA.nzval
    @test SparseArrays.SparseMatrixCSC(S; copy=false).nzval === S.nzval
    @test SparseArrays.sparse(S).nzval === S.nzval
    @test SparseArrays.issparse(S)
    @test SparseArrays.nnz(S) == AJ.nnz(S)
    @test SparseArrays.indtype(S) == Int
    @test SparseArrays.nonzeros(S) === S.nzval
    @test SparseArrays.rowvals(S) === S.rowval
    @test SparseArrays.getcolptr(S) === S.colptr
    @test SparseArrays.nzrange(S, 2) == S.colptr[2]:(S.colptr[3] - 1)
    I, J, V = SparseArrays.findnz(S)
    @test Matrix(AJ.SparseMatrixCSC(I, J, V, n, n)) == Matrix(S)
    @test_throws ArgumentError SparseArrays.nonzeros(AJ._dense_csc(randn(2, 2)))

    # Solvers accept standard SparseArrays matrices and wrappers.
    b = randn(n)
    for method in (:simplicial, :auto)
        F1 = AJ.cholesky(SA; method=method)
        F2 = AJ.cholesky(S; method=method)
        @test F1 \ b ≈ F2 \ b
        @test relres(A, F1 \ b, b) < 1e-8
        L1 = AJ.ldlt(SA; method=method)
        L2 = AJ.ldlt(S; method=method)
        @test L1 \ b ≈ L2 \ b
        @test relres(A, L1 \ b, b) < 1e-8
    end
    @test relres(A, AJ.cholesky(Symmetric(sparse(tril(A)), :L)) \ b, b) < 1e-8
    @test relres(A, AJ.ldlt(Hermitian(sparse(A), :U)) \ b, b) < 1e-8

    an_sa = AJ.analyze(SA; ordering=:natural)
    @test relres(A, AJ.factorize(an_sa, SA) \ b, b) < 1e-8
    @test relres(A, AJ.ldlt(an_sa, SA) \ b, b) < 1e-8
    R = AJ.Refactorization(SA; method=:cholesky)
    @test relres(A, R(SA) \ b, b) < 1e-8
    Rl = AJ.Refactorization(SA; method=:ldlt)
    @test relres(A, Rl(SA) \ b, b) < 1e-8
end

# ---------------------------------------------------------------------------
# Miscellaneous edge cases
# ---------------------------------------------------------------------------

@testset "Edge cases" begin
    # 0×0 and diagonal matrices.
    S0 = AJ.SparseMatrixCSC(zeros(0, 0))
    F0 = AJ.cholesky(S0)
    @test size(F0) == (0, 0)
    @test Matrix(F0) == zeros(0, 0)
    L0 = AJ.ldlt(S0)
    @test size(L0) == (0, 0)
    @test Matrix(L0) == zeros(0, 0)
    @test isempty(AJ.cholesky(S0) \ Float64[])
    @test isempty(AJ.ldlt(S0) \ Float64[])

    Sdiag = AJ.SparseMatrixCSC(Matrix(Diagonal([4.0, 9.0, 16.0])))
    Fd = AJ.cholesky(Sdiag)
    @test check_chol(Matrix(Sdiag), Fd)
    @test diag(Matrix(Fd)) ≈ [2.0, 3.0, 4.0]
    @test AJ.factor_nnz(Fd) == 3
    Ld = AJ.ldlt(Sdiag)
    @test diag(Matrix(Ld)) ≈ [4.0, 9.0, 16.0]
    @test AJ.factor_nnz(Ld) == 6

    # Mixed eltype factor/RHS promotes and solves.
    Aspd = rand_spd(12, 0.3)
    F = AJ.cholesky(AJ.SparseMatrixCSC(Aspd))
    bf32 = Float32.(randn(12))
    xf32 = F \ bf32
    @test eltype(xf32) == Float64
    @test norm(Aspd * xf32 - bf32) / norm(bf32) < 1e-6

    # SparseArrays conversion of a dense-backed AlJabr matrix.
    D = AJ._dense_csc(reshape(1.0:12.0, 3, 4))
    @test Matrix(SparseArrays.SparseMatrixCSC(D)) == reshape(1.0:12.0, 3, 4)
    @test Matrix(SparseArrays.SparseMatrixCSC(D; copy=false)) == reshape(1.0:12.0, 3, 4)

    # Parallel matrix-RHS solve path agrees with the serial path.
    S = AJ.SparseMatrixCSC(Aspd)
    B = randn(12, 4)
    Fp = AJ.cholesky(S)
    @test Fp \ B ≈ ldiv!(Fp, copy(B); parallel=:none)
    @test_throws ArgumentError ldiv!(Fp, copy(B); parallel=:bogus)
    Lp = AJ.ldlt(S)
    @test Lp \ B ≈ ldiv!(Lp, copy(B); parallel=:none)
    @test_throws ArgumentError ldiv!(Lp, copy(B); parallel=:bogus)

    # _simplicial_idx_type boundaries.
    @test AJ._simplicial_idx_type(100, 2^17 - 1, fill(10, 100)) === Int
    @test AJ._simplicial_idx_type(100, 2^17, fill(10, 100)) === Int32
    @test AJ._simplicial_idx_type(100, typemax(Int32), fill(10, 100)) === Int
    @test AJ._simplicial_idx_type(typemax(Int32) + 1, 2^17, fill(10, 100)) === Int
end
