using LinearAlgebra

function _sparse_lap2(n::Int; T=Float64)
    N = n * n
    I = Int[]
    J = Int[]
    V = T[]
    for j in 1:n, i in 1:n
        k = (j - 1) * n + i
        push!(I, k)
        push!(J, k)
        push!(V, T(4))
        if i > 1
            push!(I, k)
            push!(J, k - 1)
            push!(V, T(-1))
        end
        if i < n
            push!(I, k)
            push!(J, k + 1)
            push!(V, T(-1))
        end
        if j > 1
            push!(I, k)
            push!(J, k - n)
            push!(V, T(-1))
        end
        if j < n
            push!(I, k)
            push!(J, k + n)
            push!(V, T(-1))
        end
    end
    return Jabr.SparseMatrixCSC(I, J, V, N, N)
end

@testset "sparse matrix basics" begin
    A = _sparse_lap2(3)
    @test size(A) == (9, 9)
    @test Jabr.nnz(A) > 9
    @test Matrix(A)[1, 1] == 4
    @test istril(A) == false && istriu(A) == false
    @test issymmetric(A) && ishermitian(A)
    @test_throws DimensionMismatch Jabr.SparseMatrixCSC([1], [1], [1.0], 2, 3) * ones(2)
end

@testset "sparse Cholesky methods" begin
    A = _sparse_lap2(4)
    Ma = Matrix(A)
    b = collect(1.0:size(A, 1))
    b ./= norm(b)
    for m in (:simplicial, :ngpeyton, :baspacho, :mtl5, :blocked, :dense, :auto)
        F = Jabr.cholesky(A; method=m, ordering=:natural)
        x = F \ b
        @test norm(Ma * x - b) < 1e-10
        Lmat = F isa Jabr.AbstractSupernodal ? Matrix(F) : Matrix(F.L)
        @test norm(Lmat * Lmat' - Ma) < 1e-10
    end
    # AMD and custom permutations
    F1 = Jabr.cholesky(A; ordering=:amd)
    F2 = Jabr.cholesky(A; ordering=:nd)
    for F in (F1, F2)
        @test norm(Ma * (F \ b) - b) < 1e-10
    end
    p = reverse(collect(1:size(A, 1)))
    Fp = Jabr.cholesky(A; perm=p)
    @test Fp.p == p || invperm(Fp.p) == p || sort(Fp.p) == sort(p)
    @test norm(Ma * (Fp \ b) - b) < 1e-10
end

@testset "sparse LDLT" begin
    A = _sparse_lap2(3)
    n = size(A, 1)
    Bm = Matrix(A) - 2.2 * Matrix{Float64}(I, n, n)
    B = Jabr.SparseMatrixCSC(Bm)
    b = collect(1.0:n)
    for m in
        (:simplicial, :bunch_kaufman, :ngpeyton, :mtl5, :bunch_kaufman_supernodal, :auto)
        F = Jabr.ldlt(B; method=m, ordering=:natural)
        x = F \ b
        @test norm(Bm * x - b) < 1e-9
    end
    S = _sparse_lap2(3)
    @test norm(Matrix(S) * (Jabr.ldlt(S; ordering=:natural) \ b) - b) < 1e-10
end

@testset "sparse LU and KLU" begin
    A = _sparse_lap2(3)
    n = size(A, 1)
    Cm =
        Matrix(A) +
        0.3 * [sin(i + j) for i in 1:n, j in 1:n] .* (abs.(collect(1:n) .- collect(1:n)') .< 3)
    C = Jabr.SparseMatrixCSC(Cm)
    b = randn(n)
    for m in
        (:gilbert_peierls, :right_looking, :multifrontal, :supernodal, :klu, :dense, :auto)
        F = Jabr.lu(C; method=m, ordering=:natural)
        x = F \ b
        @test norm(Cm * x - b) < 1e-9
    end
end

@testset "sparse QR, LQ and plans" begin
    A = _sparse_lap2(3)
    n = size(A, 1)
    b = randn(n)
    for m in (:simplicial, :multifrontal, :supernodal, :dense, :auto)
        F = Jabr.qr(A; method=m, ordering=:natural)
        @test norm(Matrix(A) * (F \ b) - b) < 1e-9
    end
    # rank-revealing
    Cm = [sin(0.3 * i + 0.7 * j) * (abs(i - j) < 3 ? 1.0 : 0.0) for i in 1:12, j in 1:6]
    C = Jabr.SparseMatrixCSC(Cm)
    F = Jabr.qr(C; pivot=:rank_revealing)
    @test Jabr.rank(F) == 6
    br = randn(12)
    xr = F \ br
    @test norm(Cm' * (Cm * xr - br)) < 1e-9
    # wide LQ
    Dm = [sin(0.4 * i + 0.2 * j) * (abs(i - j) < 3 ? 1.0 : 0.0) for i in 1:6, j in 1:12]
    D = Jabr.SparseMatrixCSC(Dm)
    bd = randn(6)
    @test norm(Dm * (Jabr.lq(D) \ bd) - bd) < 1e-9
    # analyze/factorize/refactorization
    an = Jabr.analyze(A; ordering=:natural)
    F = Jabr.factorize(an, A)
    @test norm(Matrix(A) * (F \ b) - b) < 1e-9
    R = Jabr.Refactorization(A; method=:lu)
    A2 = Jabr.SparseMatrixCSC(Matrix(A) + 0.1 * Matrix{Float64}(I, n, n))
    F2 = R(A2)
    @test norm(Matrix(A2) * (F2 \ b) - b) < 1e-9
end

@testset "sparse generic scalars and complex" begin
    b = Float64.(1:9)
    A = _sparse_lap2(3)
    Ab = _sparse_lap2(3; T=BigFloat)
    bb = BigFloat.(b)
    for f in (Jabr.cholesky, Jabr.ldlt, Jabr.lu, Jabr.qr)
        F = f(Ab; ordering=:natural)
        @test Float64(norm(Matrix(Ab) * (F \ bb) - bb)) < 1e-20
    end
    N = 9
    Rm = [
        complex(randn() * (rand() > 0.7), randn() * (rand() > 0.7)) for _ in 1:N, _ in 1:N
    ]
    Hm = Rm' * Rm + Matrix{ComplexF64}(I, N, N)
    H = Jabr.SparseMatrixCSC(Hm)
    bc = randn(ComplexF64, N)
    for f in (Jabr.cholesky, Jabr.ldlt, Jabr.lu, Jabr.qr)
        F = f(H; ordering=:natural)
        @test norm(Hm * (F \ bc) - bc) < 1e-9
    end
end

@testset "sparse LinearAlgebra extension" begin
    A = _sparse_lap2(3)
    b = collect(1.0:9)
    @test norm(Matrix(A) * (cholesky(A) \ b) - b) < 1e-10
    @test norm(Matrix(A) * (lu(A) \ b) - b) < 1e-10
    @test norm(Matrix(A) * (qr(A) \ b) - b) < 1e-10
    @test norm(Matrix(A) * (ldlt(A) \ b) - b) < 1e-10
    F = cholesky(A)
    @test det(F) ≈ det(Matrix(A))
    @test logdet(F) ≈ log(abs(det(Matrix(A))))
    @test rank(F) == 9
    @test norm(A, 2) ≈ norm(Matrix(A), 2)
    y = zeros(9)
    mul!(y, A, ones(9))
    @test y ≈ Matrix(A) * ones(9)
    Fs = cholesky(Symmetric(A, :L))
    @test norm(Matrix(A) * (Fs \ b) - b) < 1e-10
end
