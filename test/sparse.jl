using LinearAlgebra
using Random
using SparseArrays: SparseArrays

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
    # structural validation: duplicates/out-of-range indices throw
    @test_throws ArgumentError Jabr.SparseMatrixCSC(2, 2, [1, 3, 3], [1, 1], [1.0, 2.0])
    # non-canonical input (unsorted or duplicate rows) is rejected; the
    # explicit `canonicalize` sorts rows and sums duplicates on copies
    @test_throws ArgumentError Jabr.SparseMatrixCSC(3, 1, [1, 3], [3, 1], [30.0, 10.0])
    @test_throws ArgumentError Jabr.SparseMatrixCSC(
        3, 1, [1, 4], [2, 1, 2], [1.0, 2.0, 3.0]
    )
    rv0 = [2, 1, 2]
    nz0 = [1.0, 2.0, 3.0]
    U = Jabr.canonicalize(3, 1, [1, 4], rv0, nz0)
    @test U.rowval == [1, 2] && U.nzval == [2.0, 4.0]
    @test rv0 == [2, 1, 2] && nz0 == [1.0, 2.0, 3.0]
    @test Matrix(Jabr.canonicalize(2, 1, [1, 3], [1, 1], [1.0, -1.0])) == zeros(2, 1)
    # the raw constructor is zero-copy
    rvc = [1, 3]
    nzc = [10.0, 30.0]
    C0 = Jabr.SparseMatrixCSC(3, 1, [1, 3], rvc, nzc)
    @test C0.rowval === rvc && C0.nzval === nzc
    @test_throws ArgumentError Jabr.SparseMatrixCSC(2, 2, [1, 2, 3], [1, 3], [1.0, 2.0])
    @test_throws ArgumentError Jabr.SparseMatrixCSC(2, 2, [1, 3, 2], [1, 2], [1.0, 2.0])
    @test_throws ArgumentError Jabr.SparseMatrixCSC([1, 3], [1, 1], [1.0, 2.0], 2, 2)
    @test_throws ArgumentError Jabr.SparseMatrixCSC([1, 1], [1, 3], [1.0, 2.0], 2, 2)
    @test Matrix(Jabr.SparseMatrixCSC([1, 1], [1, 1], [1.0, 2.0], 2, 2)) == [3.0 0; 0 0]
    # factorize forwards keywords; invalid LU pivot strategies throw everywhere
    b = collect(1.0:9.0)
    @test Matrix(A) * (Jabr.factorize(A; ordering=:natural) \ b) ≈ b
    @test Matrix(A) * (LinearAlgebra.factorize(A; ordering=:natural) \ b) ≈ b
    G = Jabr.SparseMatrixCSC(
        Matrix(A) + [i == 1 && j == 9 ? 0.5 : 0.0 for i in 1:9, j in 1:9]
    )
    @test Matrix(G) * (Jabr.factorize(G; method=:klu) \ b) ≈ b
    @test_throws ArgumentError Jabr.factorize(
        Jabr.SparseMatrixCSC([1.0 0; 1 1]); method=:klu
    )
    @test_throws ArgumentError Jabr.lu(G; pivot=:partial)
end

@testset "sparse frontal regressions" begin
    # `pivot = :within` with a fill-reducing column order: the diagonal blocks
    # must hold the diagonal of A[:, q] (used to throw SingularException).
    A = _sparse_lap2(8)
    M = Matrix(A)
    M[1, 2] -= 0.3
    M[2, 1] += 0.3
    S = Jabr.SparseMatrixCSC(M)
    b = collect(1.0:size(M, 1))
    nn = size(M, 1)
    shuffled = [mod(7k, nn) + 1 for k in 0:(nn - 1)]  # 7 is coprime with 64
    for m in (:multifrontal, :supernodal), pq in (reverse(1:nn), shuffled)
        F = Jabr.lu(S; method=m, pivot=:within, perm=collect(pq))
        @test M * (F \ b) ≈ b
        @test Matrix(F.L) * Matrix(F.U) ≈ (F.R .* M .* F.C')[F.p, F.q]
    end
    # non-isbits scalars: no reads of uninitialized front/product entries
    n = 40
    Bm = [BigFloat(sin(3i + j) * (mod(i * j, 5) == 0)) for i in 1:n, j in 1:n]
    H = Bm + Bm'
    for i in 1:n
        H[i, i] += isodd(i) ? 3 : -3
    end
    bb = BigFloat.(1:n)
    @test H * (Jabr.ldlt(Jabr.SparseMatrixCSC(H); method=:bunch_kaufman_supernodal) \ bb) ≈
        bb
    G = Jabr.SparseMatrixCSC(Bm + 2I)
    @test (Bm + 2I) * (Jabr.qr(G; method=:dense) \ bb) ≈ bb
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
        Lmat = Matrix(F.L)[invperm(F.p), :]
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
    @test Jabr.perm(Fp) == p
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

@testset "sparse symmetric/Hermitian inputs" begin
    N = 8
    Rm = [complex(sin(i + 2j), cos(3i - j)) * (abs(i - j) < 3) for i in 1:N, j in 1:N]
    Hm = Rm' * Rm + 4 * Matrix{ComplexF64}(I, N, N)
    Him = Hm - 6 * Matrix{ComplexF64}(I, N, N)  # Hermitian indefinite
    bc = ComplexF64[complex(i, -i) for i in 1:N]
    for M in (Hm, Him), uplo in (:L, :U)
        tri = uplo === :L ? tril(M) : triu(M)
        for src in (M, tri)
            V = Jabr.hermitian(Jabr.SparseMatrixCSC(src), uplo)
            @test norm(M * (Jabr.ldlt(V; ordering=:natural) \ bc) - bc) < 1e-9
            M === Hm && @test norm(M * (Jabr.cholesky(V) \ bc) - bc) < 1e-9
        end
    end
    # a complex symmetric (non-Hermitian) view would be read as Hermitian
    Cs = Jabr.SparseMatrixCSC(Rm + transpose(Rm) + 8 * Matrix{ComplexF64}(I, N, N))
    @test_throws ArgumentError Jabr.ldlt(Jabr.symmetric(Cs, :L))
    @test_throws ArgumentError Jabr.cholesky(Jabr.symmetric(Cs, :L))
    # a non-symmetric matrix with both triangles stored is rejected
    Nm = Jabr.SparseMatrixCSC([4.0 1.0 0.0; 2.0 4.0 0.0; 0.0 0.0 4.0])
    @test_throws ArgumentError Jabr.cholesky(Nm)
    @test_throws ArgumentError Jabr.ldlt(Nm)
    # explicitly stored zeros do not break value equality / symmetry
    Z = Jabr.SparseMatrixCSC(2, 2, [1, 3, 4], [1, 2, 2], [1.0, 0.0, 2.0])
    @test Z == Jabr.SparseMatrixCSC([1.0 0.0; 0.0 2.0])
    @test issymmetric(Z)
    @test Jabr.cholesky(Z) \ [1.0, 2.0] ≈ [1.0, 1.0]
end

@testset "sparse KLU determinant" begin
    M = [4.0 1.0 0.0 0.0; 0.0 3.0 0.0 2.0; 1.0 0.0 0.0 5.0; 0.0 0.0 2.0 1.0]
    F = Jabr.lu(Jabr.SparseMatrixCSC(M); method=:klu)
    @test Jabr.det(F) ≈ det(M)
    @test det(F) ≈ det(M)
    @test logabsdet(F)[1] ≈ logabsdet(M)[1]
    @test Jabr.det(Jabr.lu(Jabr.SparseMatrixCSC(zeros(0, 0)))) == 1
end

@testset "sparse Bunch–Kaufman pivot selection" begin
    # Nonsingular matrices whose leading 2×2 block is (nearly) singular: the
    # Bunch–Kaufman σ test must pick a 1×1 pivot instead of that 2×2 block.
    b = [1.0, 2.0, 3.0]
    for M in (
        [0.6 1.0 0.0; 1.0 1 / 0.6 10.0; 0.0 10.0 1.0],
        [0.005 1.0 0.0; 1.0 200.0 10.0; 0.0 10.0 1.0],
    )
        A = Jabr.SparseMatrixCSC(M)
        for m in (:bunch_kaufman, :bunch_kaufman_reach, :bunch_kaufman_supernodal, :auto)
            F = Jabr.ldlt(A; method=m, ordering=:natural)
            @test norm(M * (F \ b) - b) < 1e-10
        end
    end
    # :auto must not accept a tiny unpivoted pivot
    M = [0.6 1.0 0.0; 1.0 1 / 0.6 + 1e-13 10.0; 0.0 10.0 1.0]
    @test norm(M * (Jabr.ldlt(Jabr.SparseMatrixCSC(M); ordering=:natural) \ b) - b) < 1e-10
end

@testset "sparse solve edge cases" begin
    A = Jabr.SparseMatrixCSC([4.0 1.0 0.0; 1.0 4.0 0.0; 0.0 0.0 2.0])
    for F in (
        Jabr.cholesky(A),
        Jabr.cholesky(A; method=:ngpeyton),
        Jabr.ldlt(A),
        Jabr.lu(A),
        Jabr.lu(A; method=:klu),
    )
        @test_throws DimensionMismatch F \ ones(2)
        @test_throws DimensionMismatch F \ ones(4, 2)
        @test_throws DimensionMismatch Jabr.ldiv!(F, ones(4))
    end
    E = Jabr.SparseMatrixCSC(zeros(0, 0))
    @test Jabr.lu(E) \ Float64[] == Float64[]
    # complex dense-backed Q operator: Qᴴ applied to a vector
    Cm = ComplexF64[complex(sin(i + j), cos(i * j)) for i in 1:6, j in 1:6]
    F = Jabr.qr(Jabr.SparseMatrixCSC(Cm); method=:dense)
    Qm = Matrix(F.Q)
    bc = ComplexF64[complex(i, 1) for i in 1:6]
    @test F.Q' * bc ≈ Qm' * bc
    @test Matrix(F.Q') ≈ Qm'
end

@testset "sparse review round 3 regressions" begin
    # rank-deficient rank-revealing QR solve (dense pseudoinverse path)
    Q = [sin(3i + 7j) * (mod(i + 2j, 3) == 0) for i in 1:20, j in 1:8]
    Q[:, 5] .= Q[:, 1] .+ Q[:, 2]
    Q[:, 7] .= 0
    b = [cos(i) for i in 1:20]
    F = Jabr.qr(Jabr.SparseMatrixCSC(Q); pivot=:rank_revealing, rtol=1e-10)
    @test Jabr.rank(F) == rank(Q)
    @test F \ b ≈ pinv(Q) * b
    # an analysis for another size throws instead of reading out of bounds
    A = _sparse_lap2(4)
    A5 = _sparse_lap2(5)
    @test_throws DimensionMismatch Jabr.factorize(Jabr.analyze(A), A5)
    @test_throws DimensionMismatch Jabr.ldlt(Jabr.analyze(A), A5)
    @test_throws DimensionMismatch Jabr.lu_factorize(Jabr.lu_analyze(A), A5)
    # the raw CSC constructor never reorders the caller's arrays
    rv = [3, 1, 2]
    nz = [30.0, 10.0, 20.0]
    @test_throws ArgumentError Jabr.SparseMatrixCSC(3, 1, [1, 4], rv, nz)
    S = Jabr.canonicalize(3, 1, [1, 4], rv, nz)
    @test rv == [3, 1, 2] && nz == [30.0, 10.0, 20.0]
    @test S.rowval == [1, 2, 3] && S.nzval == [10.0, 20.0, 30.0]
    @test_throws MethodError Jabr.colamd(A; aggressive=false)
end

@testset "sparse review round 4 regressions" begin
    # logdet = log(det): negative real determinants throw, complex ones are complex
    M = [0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 2.0]
    S = Jabr.SparseMatrixCSC(M)
    @test_throws DomainError Jabr.logdet(Jabr.lu(S))
    @test_throws DomainError logdet(Jabr.ldlt(S))
    Mc = ComplexF64[2 1im 0; 0 3 1; 1 0 1 + 1im]
    @test Jabr.logdet(Jabr.lu(Jabr.SparseMatrixCSC(Mc))) ≈ logdet(Mc)
    @test Jabr.logdet(Jabr.cholesky(_sparse_lap2(3))) ≈ logdet(Matrix(_sparse_lap2(3)))
    # KLU determinant includes the sign of the per-block AMD column orders
    rng = Random.Xoshiro(2)
    Mk = [rand(rng) < 0.1 ? randn(rng) : 0.0 for i in 1:60, j in 1:60] + 1.5I
    Fk = Jabr.lu(Jabr.SparseMatrixCSC(Mk); method=:klu)
    @test prod(Jabr._perm_sign(b) for b in Fk.blkiq) == -1  # exercises the block sign
    @test Jabr.det(Fk) ≈ det(Mk)
    @test Jabr.logabsdet(Fk)[2] ≈ logabsdet(Mk)[2]
    # in-place LQ solve honors the column permutation
    W = [sin(2i + 3j) * (abs(i - j) < 4) + 3 * (i == j) for i in 1:5, j in 1:9]
    pw = [9, 3, 1, 7, 5, 2, 8, 4, 6]
    Fl = Jabr.lq(Jabr.SparseMatrixCSC(W); perm=pw)
    bw = collect(1.0:5.0)
    x = zeros(9)
    Jabr.solve!(x, Fl, bw)
    @test x ≈ pinv(W) * bw
    # F.Q / F.p follow LinearAlgebra.lq
    @test Fl.L * Matrix(Fl.Q)[1:5, :] ≈ W[:, Fl.p]
    # tall QR with an exactly zero (non-trailing) pivot and rtol = 0: the solve
    # is the minimum-norm least-squares solution, not a truncated substitution
    Mt = zeros(9, 5)
    Mt[1:2, 1:3] = [1.0 2.0 -1.0; 0.5 -1.0 3.0]
    Mt[:, 4:5] = [cos(i + j) for i in 1:9, j in 1:2]
    bt = [sin(i) for i in 1:9]
    for m in (:simplicial, :multifrontal, :supernodal, :dense)
        Ft = Jabr.qr(Jabr.SparseMatrixCSC(Mt); method=m, ordering=:natural)
        @test Ft \ bt ≈ pinv(Mt) * bt
        Fw = Jabr.qr(Jabr.SparseMatrixCSC(copy(Mt')); method=m)
        @test Fw \ bt[1:5] ≈ pinv(copy(Mt')) * bt[1:5]
    end
    # rank-revealing QR: LinearAlgebra-style default tolerance; rtol = 0 exact
    Q = [sin(i * j + i^2) for i in 1:12, j in 1:6]
    Q[:, 4] .= Q[:, 1] .+ Q[:, 2]
    bq = [cos(2i) for i in 1:12]
    Fr = Jabr.qr(Jabr.SparseMatrixCSC(Q); pivot=:rank_revealing)
    @test Fr.rtol ≈ 6 * eps(Float64)
    @test Jabr.rank(Fr) == rank(Q) == 5
    @test Fr \ bq ≈ pinv(Q) * bq
    @test Jabr.qr(Jabr.SparseMatrixCSC(Q); pivot=:rank_revealing, rtol=0).rtol == 0
    @test Jabr.qr(Jabr.SparseMatrixCSC(Q)).rtol == 0
    @test_throws ArgumentError Jabr.qr(Jabr.SparseMatrixCSC(Q); rtol=-1.0)
    # stdlib-style property names
    @test Fr.p == Fr.pcol == Fr.q == Jabr.q(Fr)
    @test Matrix(Fr.Q)[:, 1:6] * Matrix(Fr.R) ≈ Q[Fr.prow, Fr.pcol]
    A = _sparse_lap2(3)
    Ma = Matrix(A)
    Fu = Jabr.lu(A)
    @test Fu.Rs === Fu.R
    @test Matrix(Fu.L) * Matrix(Fu.U) ≈ (Fu.Rs .* Ma .* Fu.C')[Fu.p, Fu.q]
    Fc = Jabr.cholesky(A; method=:simplicial)
    @test Matrix(Fc.L) * Matrix(Fc.U) ≈ Ma[Fc.p, Fc.p]
    # an explicit parallel = true on a serial-only path throws
    b = collect(1.0:9.0)
    @test_throws ArgumentError Jabr.lu(A; method=:klu, parallel=true)
    @test_throws ArgumentError Jabr.lu(A; method=:gilbert_peierls, parallel=true)
    @test_throws ArgumentError Jabr.cholesky(A; method=:simplicial, parallel=true)
    @test_throws ArgumentError Jabr.ldlt(A; method=:bunch_kaufman, parallel=true)
    @test_throws ArgumentError Jabr.qr(A; method=:simplicial, parallel=true)
    @test_throws ArgumentError Jabr.qr(A; pivot=:rank_revealing, parallel=true)
    @test_throws ArgumentError Jabr.ldiv!(Jabr.lu(A), copy(b); parallel=true)
    @test_throws ArgumentError Jabr.amd(A; parallel=true)
    @test Ma * (Jabr.lu(A; method=:multifrontal, parallel=true) \ b) ≈ b
    @test Ma * (Jabr.cholesky(A; method=:mtl5, parallel=true) \ b) ≈ b
    @test Ma * (Jabr.lu(A; method=:klu, parallel=:auto) \ b) ≈ b
    # threaded backends accept parallel = true; `:auto` selectors never throw
    @test Ma * (Jabr.cholesky(A; method=:ngpeyton, parallel=true) \ b) ≈ b
    @test Ma * (Jabr.ldlt(A; method=:bunch_kaufman_supernodal, parallel=true) \ b) ≈ b
    @test Ma * (Jabr.qr(A; parallel=true) \ b) ≈ b
    @test Ma * (Jabr.factorize(A; parallel=true) \ b) ≈ b
    Mu = copy(Ma)
    Mu[1, 2] = -0.5   # nonsymmetric: factorize selects LU
    @test Mu * (Jabr.factorize(Jabr.SparseMatrixCSC(Mu); parallel=true) \ b) ≈ b
    Bm = [b 2b]
    @test Ma * \(Jabr.lu(A), Bm; parallel=true) ≈ Bm
    @test Matrix(transpose(A; parallel=true)) == Matrix(A; parallel=true)'
end

@testset "sparse review round 6 regressions" begin
    # `lu` defaults to `method = :auto`, which accepts `parallel = true`
    A = _sparse_lap2(8)
    n = size(A, 1)
    pr = [mod(7k, n) + 1 for k in 0:(n - 1)]  # scrambles the banded order
    Ms = Matrix(A)[pr, pr]
    S = Jabr.SparseMatrixCSC(Ms)
    b = collect(1.0:n)
    F = Jabr.lu(S)
    @test Ms * (F \ b) ≈ b
    @test F.p == F.q  # SPD: the Cholesky-based split, no row pivoting
    @test Matrix(F.L) * Matrix(F.U) ≈ (F.R .* Ms .* F.C')[F.p, F.q]
    @test Ms * (Jabr.lu(S; parallel=true) \ b) ≈ b
    Mu = copy(Ms)
    Mu[1, 2] += 0.7
    Su = Jabr.SparseMatrixCSC(Mu)
    @test Mu * (Jabr.lu(Su; parallel=true) \ b) ≈ b
    @test Mu * (Jabr.lu_factorize(Jabr.lu_analyze(Su), Su; parallel=true) \ b) ≈ b
    @test_throws ArgumentError Jabr.lu_factorize(nothing, Su)
    # `ldiv!` overwrites the RHS for every factor, as the dense `ldiv!`
    Fq = Jabr.qr(Su)
    bq = copy(b)
    @test Jabr.ldiv!(Fq, bq) === bq && Mu * bq ≈ b
    Bq = [b 2b]
    @test Jabr.ldiv!(Fq, Bq; parallel=true) === Bq && Mu * Bq ≈ [b 2b]
    Tm = [sin(i + 2j) * (abs(i - j) < 3) + 3 * (i == j) for i in 1:12, j in 1:6]
    bt = collect(1.0:12.0)
    bt2 = copy(bt)
    Jabr.ldiv!(Jabr.qr(Jabr.SparseMatrixCSC(Tm)), bt2)
    @test bt2[1:6] ≈ Tm \ bt
    W = Jabr.SparseMatrixCSC(copy(Tm'))
    @test_throws DimensionMismatch Jabr.ldiv!(Jabr.qr(W), bt[1:6])
    @test_throws DimensionMismatch Jabr.ldiv!(Jabr.lq(W), bt[1:6])
    for Fx in (F, Jabr.lu(Su; method=:klu), Fq, Jabr.cholesky(S), Jabr.ldlt(S))
        Mx = Fx isa Union{Jabr.LuFactor,Jabr.KluFactor,Jabr.QrFactor} && Fx !== F ? Mu : Ms
        y = copy(b)
        LinearAlgebra.ldiv!(Fx, y)
        @test Mx * y ≈ b
    end
    # symmetric/Hermitian views: O(nnz) materialization, Hermitian diagonal is
    # real, complex symmetric views are mirrored without conjugation
    Mc = ComplexF64[
        (abs(i - j) < 3) * complex(sin(i + j), cos(i * j)) for i in 1:9, j in 1:9
    ]
    Mc += 6I
    Mc[1, 1] += 0.5im
    Pc = Jabr.SparseMatrixCSC(Mc)
    bc = ComplexF64.(1:9)
    for up in (:U, :L)
        Mh = Matrix(Hermitian(Mc, up))
        Vh = Jabr.hermitian(Pc, up)
        @test Mh * (Jabr.lu(Vh) \ bc) ≈ bc
        @test Jabr.factorize(Vh) isa Jabr.LdltBunchKaufmanFactor
        @test Mh * (Jabr.factorize(Vh) \ bc) ≈ bc
        Msy = Matrix(Symmetric(Mc, up))
        Vs = Jabr.symmetric(Pc, up)
        @test Msy * (Jabr.lu(Vs) \ bc) ≈ bc
        @test Msy * (Jabr.factorize(Vs) \ bc) ≈ bc
    end
end

@testset "sparse adjoint and transpose solves" begin
    for T in (Float64, ComplexF64)
        # a reducible (4 BTF blocks) unsymmetric matrix with scrambled rows/columns
        n = 14
        M = zeros(T, n, n)
        blocks = (1:4, 5:5, 6:10, 11:14)
        for (a, r) in enumerate(blocks), (c, s) in enumerate(blocks)
            c < a && continue
            for j in s, i in r
                v = sin(3i + 5j) + (T <: Complex ? im * cos(i - 2j) : 0)
                (c > a ? (i + j) % 3 == 0 : true) && (M[i, j] = v)
            end
            c == a && (M[r, r] += 4I)
        end
        pr = [mod(5k, n) + 1 for k in 0:(n - 1)]
        pc = [mod(3k + 1, n) + 1 for k in 0:(n - 1)]
        Md = M[pr, pc]
        A = Jabr.SparseMatrixCSC(Md)
        b = T.(1:n)
        B = [b reverse(b)]
        for method in (:auto, :gilbert_peierls, :multifrontal, :klu, :dense),
            sc in (true, false)

            F = Jabr.lu(A; method=method, scale=sc)
            @test F' \ b ≈ Md' \ b
            @test transpose(F) \ B ≈ transpose(Md) \ B
            y = copy(b)
            @test LinearAlgebra.ldiv!(transpose(F), y) === y && y ≈ transpose(Md) \ b
            @test (F')' === F && transpose(transpose(F)) === F && size(F') == (n, n)
        end
        @test length(Jabr.lu(A; method=:klu).blocks) == 4
        # SPD `:auto` LU (Cholesky split) and the Hermitian factors
        S = Matrix(_sparse_lap2(4; T=T))
        T <: Complex && (S += 0.3im * (diagm(1 => ones(15)) - diagm(-1 => ones(15))))
        Sj = Jabr.SparseMatrixCSC(S)
        bs = T.(1:16)
        Fs = Jabr.lu(Sj)
        @test Fs.p == Fs.q
        @test Fs' \ bs ≈ S' \ bs
        @test transpose(Fs) \ bs ≈ transpose(S) \ bs
        for G in (Jabr.cholesky(Sj), Jabr.ldlt(Sj), Jabr.ldlt(Sj; method=:bunch_kaufman))
            @test G' === G
            @test (T <: Real) == (transpose(G) === G)
            @test transpose(G) \ bs ≈ transpose(S) \ bs
            Y = [bs 2bs]
            @test Jabr.ldiv!(transpose(G), Y) === Y && Y ≈ transpose(S) \ [bs 2bs]
        end
    end
    F = Jabr.lu(Jabr.SparseMatrixCSC([4.0 1.0; 2.0 5.0]))
    @test_throws DimensionMismatch F' \ ones(3)
    @test_throws ArgumentError Jabr.ldiv!(F', ones(2); parallel=true)
    # LinearAlgebra's lu/qr on symmetric wrappers of sparse matrices forward to Jabr
    P = _sparse_lap2(3)
    @test LinearAlgebra.lu(Symmetric(P)) isa Jabr.LuFactor
    @test LinearAlgebra.lu(Jabr.hermitian(P, :L)) isa Jabr.LuFactor
    @test LinearAlgebra.qr(Symmetric(P)) isa Jabr.QrFactor
end

@testset "sparse adjoint solves: dense-backed, solve!, RHS safety (round 8)" begin
    M =
        [4.0 1.0 0.5; 2.0 5.0 1.0; 0.0 1.0 3.0] +
        im * [0.0 0.5 0.0; 0.2 0.0 0.3; 0.1 0.0 0.0]
    b = ComplexF64[1, 2im, 3]
    # a dense-backed (full, non-packed) L/U factor: forward and adjoint solves
    # (the forward path once ran BLAS on the longer pooled scratch buffer)
    Jabr.lu(Jabr.SparseMatrixCSC(rand(9, 9) + 9I)) \ rand(9)  # grow the pooled scratch
    Fd = LinearAlgebra.lu(M, NoPivot())
    F = Jabr.LuFactor(
        Jabr._dense_csc(Fd.L),
        Jabr._dense_csc(Fd.U),
        [1, 2, 3],
        [1, 2, 3],
        [1, 2, 3],
        [1, 2, 3],
    )
    @test F \ b ≈ M \ b
    @test F' \ b ≈ M' \ b
    @test transpose(F) \ b ≈ transpose(M) \ b
    # `Jabr.solve!(x, F', b)` as for the untransposed factors
    Fs = Jabr.lu(Jabr.SparseMatrixCSC(M))
    x = zeros(ComplexF64, 3)
    @test Jabr.solve!(x, Fs', b) === x && x ≈ M' \ b
    @test Jabr.solve!(x, transpose(Jabr.lu(Jabr.SparseMatrixCSC(M); method=:klu)), b) ≈
        transpose(M) \ b
    # a complex Cholesky transpose solve leaves the RHS intact when it throws
    H = M * M' + 3I
    G = Jabr.cholesky(Jabr.SparseMatrixCSC(H))
    @test Jabr.solve!(x, transpose(G), b) ≈ transpose(H) \ b
    y = copy(b)
    @test_throws ArgumentError Jabr.ldiv!(transpose(G), y; parallel=true)
    @test y == b
    @test_throws DimensionMismatch Jabr.ldiv!(transpose(G), [b; 1])
    # KLU refactorization with a different size is a DimensionMismatch
    an = Jabr.klu_analyze(Jabr.SparseMatrixCSC(M))
    @test_throws DimensionMismatch Jabr.klu_factorize(an, Jabr.SparseMatrixCSC(rand(4, 4)))
end

@testset "sparse review round 9 regressions" begin
    # the QR `Q` operator checks operand sizes (the identity-row-permutation
    # path once read/wrote out of bounds under `@inbounds`) and the allocating
    # products promote like LinearAlgebra's
    C = ComplexF64[
        complex(sin(i + 2j), cos(i * j)) * (mod(i + j, 3) != 0) for i in 1:8, j in 1:5
    ]
    for method in (:dense, :simplicial, :multifrontal)
        F = Jabr.qr(Jabr.SparseMatrixCSC(C); method=method)
        Q = F.Q
        Qm = Matrix(Q)
        for v in (ones(ComplexF64, 7), ones(ComplexF64, 9), ones(ComplexF64, 7, 2))
            @test_throws DimensionMismatch Q * v
            @test_throws DimensionMismatch Q' * v
        end
        @test_throws DimensionMismatch ones(2, 7) * Q
        @test_throws DimensionMismatch ones(ComplexF64, 8) * Q  # an 8×1 matrix
        @test Q * collect(1.0:8) ≈ Qm * collect(1.0:8)
        @test Q' * collect(1:8) ≈ Qm' * collect(1:8)
        @test transpose(collect(1.0:8)) * Q ≈ transpose(collect(1.0:8)) * Qm
    end
    Fr = Jabr.qr(Jabr.SparseMatrixCSC(real(C)); method=:dense)
    @test Fr.Q * ComplexF64[1:8;] ≈ Matrix(Fr.Q) * ComplexF64[1:8;]
    @test eltype(Fr.Q * collect(1:8)) == Float64

    # `factorize` of a triangular sparse matrix solves (eltype was `Any`)
    Lm = [2.0 0 0; 1 3 0; 0 1 4]
    for M in (Lm, copy(Lm'))
        Ft = Jabr.factorize(Jabr.SparseMatrixCSC(M))
        @test Ft isa Jabr.SparseTriangular{Float64}
        @test Ft \ [1.0, 2, 3] ≈ M \ [1.0, 2, 3]
        @test Ft \ ComplexF64[1, 2im, 3] ≈ M \ ComplexF64[1, 2im, 3]
    end

    # LQ transpose solves and `solve!` with adjoint/transpose LQ factors
    W = ComplexF64[
        complex(cos(i + 3j), sin(i - j)) * (mod(i * j, 4) != 1) for i in 1:4, j in 1:7
    ]
    W[1:4, 1:4] += 4I
    Fl = Jabr.lq(Jabr.SparseMatrixCSC(W))
    c = ComplexF64[1:7;]
    @test transpose(Fl) \ c ≈ transpose(W) \ c
    @test transpose(Fl) \ [c c] ≈ transpose(W) \ [c c]
    x = zeros(ComplexF64, 4)
    @test Jabr.solve!(x, transpose(Fl), c) === x && x ≈ transpose(W) \ c
    @test Jabr.solve!(x, Fl', c) ≈ W' \ c
    @test Jabr.ldiv!(transpose(Fl), copy(c))[1:4] ≈ transpose(W) \ c
    @test_throws DimensionMismatch Jabr.solve!(zeros(ComplexF64, 5), Fl', c)
    Flr = Jabr.lq(Jabr.SparseMatrixCSC(real(W)))
    @test transpose(Flr) \ real(c) ≈ transpose(real(W)) \ real(c)

    # SparseArrays interop: O(nnz) conversion (stored zeros dropped, any index
    # type), no silent dense factorization, and a clear error for raw arrays
    # that can't be wrapped without a copy
    S = SparseArrays.sparse([1, 2, 3, 1], [1, 2, 3, 3], [2.0, 0.0, 4.0, 1.0], 3, 3)
    A = Jabr.SparseMatrixCSC(S)
    @test Jabr.nnz(A) == 3 && Matrix(A) == Matrix(S)
    @test Matrix(Jabr.SparseMatrixCSC(SparseArrays.SparseMatrixCSC{Float64,Int32}(S))) ==
        Matrix(S)
    @test_throws ArgumentError Jabr.lu(S)
    @test_throws ArgumentError Jabr.factorize(S)
    @test_throws ArgumentError Jabr.SparseMatrixCSC(
        SparseArrays.SparseMatrixCSC(2, 2, [1, 3, 3], [2, 1], [1.0, 2.0])
    )
    @test_throws ArgumentError Jabr.SparseMatrixCSC(
        2, 2, Int32[1, 2, 3], Int32[1, 2], [1.0, 2.0]
    )
end

@testset "sparse review round 10 regressions" begin
    # `Matrix(F)` reconstructs `A` for every sparse factor (it returned `L` for
    # Cholesky, `R` for QR, `A[p, p]` for LDLᵀ and had no LU/KLU method), and
    # the supernodal factors expose `F.L`/`F.U`/`F.D` like the simplicial ones
    n = 6
    B = ComplexF64[
        complex(cos(i + 2j), sin(i * j)) * (mod(i + j, 3) == 0) for i in 1:n, j in 1:n
    ]
    H = B' * B + 8I
    K = H - 14I                           # Hermitian indefinite
    G = B + 5I
    Hs, Ks, Gs = Jabr.SparseMatrixCSC(H), Jabr.SparseMatrixCSC(K), Jabr.SparseMatrixCSC(G)
    for m in (:simplicial, :ngpeyton, :baspacho, :mtl5)
        F = Jabr.cholesky(Hs; method=m)
        @test Matrix(F) ≈ H
        @test Matrix(F.L * F.U) ≈ H[F.p, F.p]
    end
    for m in (:simplicial, :ngpeyton, :bunch_kaufman, :bunch_kaufman_supernodal)
        F = Jabr.ldlt(m in (:simplicial, :ngpeyton) ? Hs : Ks; method=m)
        M = m in (:simplicial, :ngpeyton) ? H : K
        @test Matrix(F) ≈ M
        @test Matrix(F.L * F.D * F.L') ≈ M[F.p, F.p]
    end
    for m in (:gilbert_peierls, :multifrontal, :klu)
        @test Matrix(Jabr.lu(Gs; method=m)) ≈ G
    end
    Bt = zeros(6, 6)                      # several BTF blocks for KLU
    Bt[1:2, 1:2] = [4 1; 2 5]
    Bt[3:4, 3:4] = [3 1; 1 6]
    Bt[5:6, 5:6] = [7 2; 1 3]
    Bt[1, 4], Bt[2, 6], Bt[3, 5] = 1, 2, 3
    Bt = Bt[[4, 1, 6, 2, 5, 3], [2, 5, 1, 6, 3, 4]]
    @test Matrix(Jabr.lu(Jabr.SparseMatrixCSC(Bt); method=:klu)) ≈ Bt
    @test Matrix(Jabr.qr(Gs)) ≈ G
    @test Matrix(Jabr.qr(Jabr.SparseMatrixCSC(G[:, 1:4]))) ≈ G[:, 1:4]
    @test eltype(typeof(Jabr.lu(Gs))) == ComplexF64
    @test eltype(typeof(Jabr.lu(Gs)')) == ComplexF64

    # `A ± λI` stays sparse (it was a dense `Matrix`, factored densely)
    @test Gs + 2I isa Jabr.SparseMatrixCSC && Matrix(Gs + 2I) ≈ G + 2I
    @test Matrix(2I - Gs) ≈ 2I - G
    @test Jabr.cholesky(Jabr.SparseMatrixCSC(B' * B) + 8I) isa
        Jabr.AbstractNativeLinearAlgebra

    # a bare complex matrix with a non-real diagonal is not Hermitian
    Hi = copy(H)
    Hi[1, 1] += 1im
    @test_throws ArgumentError Jabr.cholesky(Jabr.SparseMatrixCSC(Hi))
    @test_throws ArgumentError Jabr.ldlt(Jabr.SparseMatrixCSC(tril(Hi)))
    @test Jabr.cholesky(Jabr.hermitian(Jabr.SparseMatrixCSC(Hi), :L)) \ ones(n) ≈
        H \ ones(n)

    # symmetric/Hermitian views of a SparseArrays matrix don't run densely
    S = SparseArrays.sparse(real(H))
    @test_throws ArgumentError Jabr.cholesky(Jabr.symmetric(S, :L))
    @test_throws ArgumentError Jabr.lu(Jabr.hermitian(S, :U))
end

@testset "sparse review round 11 regressions" begin
    # the supernodal Bunch–Kaufman LDLᴴ kept the rounding-level imaginary part of
    # complex Hermitian 1×1 pivots, which compounded into ~1e-4 residuals
    rng = Random.Xoshiro(11)
    n = 200
    B = SparseArrays.sprandn(rng, n, n, 0.3) + im * SparseArrays.sprandn(rng, n, n, 0.3)
    K = B + B' + SparseArrays.spdiagm(0 => [(-1.0)^i * 3 for i in 1:n])
    Kd = Matrix(K)
    b = ComplexF64[cos(i) + im * sin(2i) for i in 1:n]
    Fk = Jabr.ldlt(Jabr.SparseMatrixCSC(K); method=:bunch_kaufman_supernodal)
    @test norm(Kd * (Fk \ b) - b) / norm(b) < 1e-10
    @test all(iszero ∘ imag, Fk.Ddiag)

    # `issuccess` and `check = false` as in LinearAlgebra: a failed sparse
    # factorization returns a `FailedSparseFactor` whose uses rethrow the failure
    Ai = Jabr.SparseMatrixCSC([4.0 1 0; 1 -3 1; 0 1 2])
    for m in (:auto, :simplicial, :ngpeyton, :mtl5, :dense)
        G = Jabr.cholesky(Ai; method=m, check=false)
        @test !Jabr.issuccess(G) && !issuccess(G) && G.info == 2
        @test_throws Jabr.PosDefException G \ ones(3)
        @test_throws Jabr.PosDefException G.L
        @test_throws Jabr.PosDefException Jabr.det(G)
    end
    @test_throws Jabr.PosDefException Jabr.cholesky(Ai)
    @test Jabr.issuccess(Jabr.cholesky(Ai + 10I; check=false))
    @test !Jabr.issuccess(Jabr.factorize(Jabr.analyze(Ai), Ai; check=false))
    Sg = Jabr.SparseMatrixCSC([1.0 1 0; 1 1 0; 0 0 1])
    @test !Jabr.issuccess(Jabr.lu(Sg; check=false))
    @test !issuccess(lu(Sg; check=false))
    @test !Jabr.issuccess(Jabr.ldlt(Sg; method=:simplicial, check=false))
    Gs = Jabr.SparseMatrixCSC([4.0 1 0; 1 5 2; 0 1 6])
    @test Jabr.issuccess(Jabr.lu(Gs)) && Jabr.issuccess(Jabr.lu(Gs)')
    @test Jabr.issuccess(Jabr.qr(Gs)) && issuccess(Jabr.cholesky(Gs + Gs'))
    @test issuccess(Jabr.cholesky(Jabr.colmajor([2.0 1; 1 2])))

    # `det` and adjoint/transpose solves of a sparse triangular factor
    for M in (ComplexF64[2 0 0; 1 + im 3 0; 0 2im 4], [2.0 0 0; 1 3 0; 0 2 -4])
        for Mt in (M, copy(transpose(M)))
            Ft = Jabr.factorize(Jabr.SparseMatrixCSC(Mt))
            @test Ft isa Jabr.SparseTriangular
            c = eltype(M)[1, 2, 3]
            @test Ft' \ c ≈ Mt' \ c
            @test transpose(Ft) \ [c 2c] ≈ transpose(Mt) \ [c 2c]
            @test Jabr.solve!(similar(c), Ft', c) ≈ Mt' \ c
            @test Jabr.det(Ft) ≈ det(Mt) && det(Ft) ≈ det(Mt)
            @test all(Jabr.logabsdet(Ft) .≈ logabsdet(Mt))
        end
    end
    @test_throws Jabr.SingularException Jabr.factorize(
        Jabr.SparseMatrixCSC([1.0 0 0; 1 0 0; 0 2 3])
    )' \ ones(3)

    # a dense-backed factor `L` (dense Cholesky path) solves and orders like a
    # sparse one (the triangular kernels read its empty CSC arrays: a wrong
    # `SingularException`, and `amd` crashed)
    Md = [4.0 1 0.5; 1 3 0.2; 0.5 0.2 5]
    Ld = Jabr.cholesky(Jabr.SparseMatrixCSC(Md); method=:dense).L
    @test Ld.dense
    c = [1.0, 2, 3]
    @test Ld \ c ≈ Matrix(Ld) \ c
    @test Jabr.ldiv!(Ld, copy(c)) ≈ Matrix(Ld) \ c
    @test Jabr.factorize(Ld) \ [c c] ≈ Matrix(Ld) \ [c c]
    for f in (Jabr.amd, Jabr.colamd, Jabr.nested_dissection, Jabr.etree)
        @test length(f(Ld)) == 3
    end

    # `amd` orders the symmetric structure `A + Aᵀ` of an unsymmetric pattern
    Su = SparseArrays.sprandn(Random.Xoshiro(3), 60, 60, 0.05) + I
    @test Jabr.amd(Jabr.SparseMatrixCSC(Su)) ==
        Jabr.amd(Jabr.SparseMatrixCSC(abs.(Su) + abs.(Su')))
end

@testset "sparse review round 12 regressions" begin
    # an exactly singular matrix: the Bunch–Kaufman factor (also the `:auto`
    # replay and `factorize`) counts the zero pivot but its solve threw nothing
    # and returned NaN
    Sg = Jabr.SparseMatrixCSC([1.0 1 0; 1 1 0; 0 0 1])
    for F in (Jabr.ldlt(Sg), Jabr.ldlt(Sg; method=:bunch_kaufman), Jabr.factorize(Sg))
        @test Jabr.inertia(F) == (2, 0, 1)
        @test_throws Jabr.SingularException F \ ones(3)
        @test_throws Jabr.SingularException Jabr.ldiv!(F, ones(3, 2))
    end
    # `method = :dense` LU returned a singular factor (the other LU backends throw)
    @test_throws Jabr.SingularException Jabr.lu(Sg; method=:dense)
    @test !Jabr.issuccess(Jabr.lu(Sg; method=:dense, check=false))
    # `check` reaches `lu_factorize`/`klu_factorize` (and their plans)
    for m in (:lu, :klu)
        R = Jabr.Refactorization(Sg; method=m)
        @test_throws Jabr.SingularException R(Sg)
        @test R(Sg; check=false).info == 2
    end
    # a structurally singular KLU failure reported `info == 0` (LinearAlgebra's
    # success code); it is the structural rank plus one
    Ss = Jabr.SparseMatrixCSC([1.0 1 0; 0 0 0; 0 1 1])
    @test Jabr.lu(Ss; method=:klu, check=false).info == 3
    @test_throws Jabr.PosDefException Jabr.inertia(Jabr.cholesky(-Sg; check=false))

    # `:lu`/`:qr` plans accepted a different sparsity pattern
    A = Jabr.SparseMatrixCSC([4.0 1 0; 1 5 2; 0 1 6])
    A2 = Jabr.SparseMatrixCSC([4.0 1 1; 1 5 2; 0 1 6])
    for m in (:lu, :qr)
        R = Jabr.Refactorization(A; method=m)
        @test R(2A) \ ones(3) ≈ (Matrix(2A) \ ones(3))
        @test_throws ArgumentError R(A2)
        @test_throws ArgumentError R(Matrix(A))
        @test_throws DimensionMismatch R(Jabr.SparseMatrixCSC([1.0 0; 0 1]))
    end
    Rd = Jabr.Refactorization(Matrix(A); method=:lu)
    @test Rd(Matrix(A2)) \ ones(3) ≈ Matrix(A2) \ ones(3)
    @test_throws ArgumentError Rd(A)

    # an explicit `ordering = :amd` is AMD; only `:auto` (the default) picks
    # geometric nested dissection on a 2-D grid or the natural banded order
    G = _sparse_lap2(12)
    pg = Jabr.geometric_nested_dissection(G)
    @test Jabr.perm(Jabr.cholesky(G)) == Jabr.perm(Jabr.cholesky(G; ordering=:auto)) == pg
    @test Jabr.perm(Jabr.cholesky(G; ordering=:amd)) == Jabr.amd(G)
    @test Jabr.perm(Jabr.ldlt(G; ordering=:amd, method=:simplicial)) == Jabr.amd(G)
    @test Jabr.perm(Jabr.analyze(G; ordering=:amd)) == Jabr.amd(G)
    Tb = Jabr.SparseMatrixCSC(Matrix(SymTridiagonal(fill(4.0, 30), fill(-1.0, 29))))
    @test Jabr.perm(Jabr.cholesky(Tb)) == 1:30
    @test Jabr.perm(Jabr.cholesky(Tb; ordering=:amd)) == Jabr.amd(Tb)
    # the blocked backend honors the ordering of the node graph
    Bm = kron(Matrix(_sparse_lap2(4)), [3.0 1; 1 3])
    B = Jabr.SparseMatrixCSC(Bm)
    for o in (:auto, :amd, :natural)
        F = Jabr.cholesky(B; method=:blocked, ordering=o)
        @test Bm * (F \ ones(32)) ≈ ones(32)
    end
    @test Jabr.perm(Jabr.cholesky(B; method=:blocked, ordering=:natural)) == 1:32
end

@testset "sparse review round 13 regressions" begin
    A = Jabr.SparseMatrixCSC([4.0 1 0; 1 4 1; 0 1 4])
    Aunsym = Jabr.SparseMatrixCSC([4.0 1 0; 2 5 1; 0 3 6])
    # non-finite entries were accepted and solved to NaN (or a wrong residual)
    # with `issuccess == true`; a NaN pivot also crashed the pivoted LDLᵀ
    for bad in (Inf, -Inf, NaN), T in (Float64, ComplexF32)
        M = T[4 1 0; 1 4 1; 0 1 4]
        M[2, 2] = bad
        S = Jabr.SparseMatrixCSC(M)
        for f in (
            () -> Jabr.cholesky(S),
            () -> Jabr.cholesky(S; check=false),
            () -> Jabr.cholesky(S; method=:dense),
            () -> Jabr.ldlt(S),
            () -> Jabr.ldlt(S; method=:bunch_kaufman_supernodal, check=false),
            () -> Jabr.lu(S),
            () -> Jabr.lu(S; method=:klu, check=false),
            () -> Jabr.lu(S; method=:dense),
            () -> Jabr.qr(S),
            () -> Jabr.qr(S; method=:dense),
            () -> Jabr.factorize(S),
            () -> Jabr.factorize(Jabr.analyze(A), S),
            () -> Jabr.ldlt(Jabr.analyze(A), S),
            () -> Jabr.Refactorization(A; method=:klu)(S),
            () -> Jabr.lq(S),
        )
            @test_throws ArgumentError f()
        end
    end
    # a view ignores a non-finite entry in the triangle it does not reference
    Mu = [4.0 1 0; NaN 4 1; 0 NaN 4]
    @test Matrix(A) *
          (Jabr.cholesky(Jabr.symmetric(Jabr.SparseMatrixCSC(Mu), :U)) \ ones(3)) ≈ ones(3)
    @test_throws ArgumentError Jabr.cholesky(Jabr.symmetric(Jabr.SparseMatrixCSC(Mu), :L))

    # integer/rational matrices threw `InexactError`/`OverflowError` mid-factorization
    for M in ([2 1; 1 2], Rational{Int}[2 1; 1 2], Complex{Int}[2 1; 1 2])
        S = Jabr.SparseMatrixCSC(M)
        for f in (Jabr.cholesky, Jabr.ldlt, Jabr.lu, Jabr.qr, Jabr.factorize)
            @test_throws ArgumentError f(S)
        end
    end

    # a plain matrix storing one triangle, or unsymmetric, was silently read from
    # one triangle (also through `method = :dense`); views keep that semantics
    Up = Jabr.SparseMatrixCSC([2.0 1; 0 2])
    for S in (Up, transpose(Up), Aunsym), m in (:auto, :simplicial, :dense, :mtl5)
        @test_throws ArgumentError Jabr.cholesky(S; method=m)
    end
    for S in (Up, Aunsym)
        @test_throws ArgumentError Jabr.ldlt(S)
        @test_throws ArgumentError Jabr.factorize(Jabr.analyze(A), Aunsym)
    end
    @test Jabr.cholesky(Jabr.symmetric(Up, :U)) \ [3.0, 3.0] ≈ [1.0, 1.0]
    @test Jabr.ldlt(Jabr.hermitian(transpose(Up), :L)) \ [3.0, 3.0] ≈ [1.0, 1.0]

    # a singular Bunch–Kaufman factor reported `issuccess == true`
    Sg = Jabr.SparseMatrixCSC([1.0 1 0; 1 1 0; 0 0 1])
    for F in (
        Jabr.ldlt(Sg),
        Jabr.ldlt(Sg; method=:bunch_kaufman),
        Jabr.ldlt(Sg; method=:bunch_kaufman_reach),
        Jabr.ldlt(Sg; method=:bunch_kaufman_supernodal),
        Jabr.factorize(Sg),
    )
        @test !Jabr.issuccess(F)
        @test !LinearAlgebra.issuccess(F)
        @test_throws Jabr.SingularException F \ ones(3)
    end
    @test Jabr.issuccess(Jabr.ldlt(A; method=:bunch_kaufman))

    # finite matrices at the extremes of the range: the LU scaling (both sides
    # from the sums of `A`) underflowed to subnormals/zero (false
    # `SingularException`) or overflowed (NaN solve reported as success); a
    # subnormal pivot's `inv` overflowed (NaN), and the pivoted LDLᵀ indexed
    # with a missing partner under `@inbounds` (segfault)
    G = Matrix(_sparse_lap2(5))
    for s in (1e307, 1e-310)
        S = Jabr.SparseMatrixCSC(G .* s)
        b = (G .* s) * ones(25)
        for m in (:auto, :gilbert_peierls, :multifrontal, :supernodal, :dense, :klu)
            @test Jabr.lu(S; method=m) \ b ≈ ones(25)
        end
        s < 1 && for m in (:multifrontal, :supernodal, :dense)
            @test Jabr.lu(S; method=m, scale=false) \ b ≈ ones(25)
        end
        for m in (:auto, :bunch_kaufman, :bunch_kaufman_supernodal)
            @test Jabr.ldlt(S; method=m) \ b ≈ ones(25)
        end
        @test Jabr.cholesky(S) \ b ≈ ones(25)
    end
    # the unpivoted LDLᵀ multipliers of a subnormal matrix overflow: an error,
    # not a factor that solves to NaN
    St = Jabr.SparseMatrixCSC(G .* 1e-310)
    for m in (:simplicial, :ngpeyton, :mtl5)
        @test_throws OverflowError Jabr.ldlt(St; method=m)
    end

    # unpivoted `ldlt(:auto)` with large element growth on an indefinite matrix
    # (pivots not tiny) was kept: 1e4× the pivoted backward error
    δ = 1e-4
    Mg = [δ 1 0; 1 δ 0; 0 0 1]
    Fg = Jabr.ldlt(Jabr.SparseMatrixCSC(Mg))
    @test Fg isa Jabr.LdltBunchKaufmanFactor
    bg = Mg * [1.0, 2, 3]
    @test norm(Mg * (Fg \ bg) - bg) <= 10 * eps() * norm(bg)
    # definite and well-conditioned indefinite factors stay unpivoted
    @test !(Jabr.ldlt(A) isa Jabr.LdltBunchKaufmanFactor)
    @test !(
        Jabr.ldlt(Jabr.SparseMatrixCSC([4.0 1 0; 1 -4 1; 0 1 4])) isa
        Jabr.LdltBunchKaufmanFactor
    )
end

# A minimal vector with 0-based axes (OffsetArrays is not a test dependency).
struct _R14OffsetVec{T} <: AbstractVector{T}
    v::Vector{T}
end
Base.axes(o::_R14OffsetVec) = (Base.IdentityUnitRange(0:(length(o.v) - 1)),)
Base.size(o::_R14OffsetVec) = size(o.v)
Base.getindex(o::_R14OffsetVec, i::Int) = o.v[i + 1]
Base.setindex!(o::_R14OffsetVec, x, i::Int) = (o.v[i + 1] = x)

@testset "sparse review round 14 regressions" begin
    A = Jabr.SparseMatrixCSC([4.0 1 0; 1 4 1; 0 1 4])
    b = [1.0, 2, 3]

    # `shift` was unchecked on the dense paths (a negative shift was applied)
    # and accepted `Inf`; a `Float64` shift promoted a `Float32` sparse matrix
    # to a `Float64` factor (the dense paths kept `Float32`)
    @test_throws ArgumentError Jabr.cholesky(A; method=:dense, shift=-1.0)
    @test_throws ArgumentError Jabr.lu(A; method=:dense, shift=-1.0)
    for f in (Jabr.cholesky, Jabr.ldlt, Jabr.lu)
        @test_throws ArgumentError f(A; shift=Inf)
        @test_throws ArgumentError f(A; shift=NaN)
    end
    A32 = Jabr.SparseMatrixCSC(Float32[4 1 0; 1 4 1; 0 1 4])
    for f in (Jabr.cholesky, Jabr.ldlt, Jabr.lu)
        F = f(A32; shift=0.5)
        @test eltype(F) === Float32
        @test F \ Float32[1, 2, 3] ≈
            (Float32[4 1 0; 1 4 1; 0 1 4] + 0.5f0 * I) \ Float32[1, 2, 3]
    end

    # `ldiv!` with a diagonal sparse matrix (or its `factorize` result) wrote
    # past a short RHS under `@inbounds`; `\` truncated an integer RHS
    D = Jabr.SparseMatrixCSC([2.0 0 0; 0 4 0; 0 0 8])
    @test_throws DimensionMismatch Jabr.ldiv!(D, [1.0, 2])
    @test_throws DimensionMismatch Jabr.ldiv!(Jabr.factorize(D), [1.0, 2])
    @test Jabr.factorize(D) \ [1, 1, 1] ≈ [0.5, 0.25, 0.125]
    # a singular diagonal throws before the RHS is modified
    y = [1.0, 2, 3]
    @test_throws Jabr.SingularException Jabr.ldiv!(
        Jabr.SparseMatrixCSC([2.0 0 0; 0 4 0; 0 0 0]), y
    )
    @test y == [1.0, 2, 3]

    # the Bunch–Kaufman 2×2 pivot determinant `a·c - |b|²` overflowed for
    # entries ≳ 1e154 (NaN solve, `issuccess == true`) and underflowed for
    # entries ≲ 1e-154 (false `SingularException`/`OverflowError`)
    for sc in (1e-170, 1e170, 1e-300, 1e300)
        Mk = [0 sc 0 0; sc 0 0 0; 0 0 1 2; 0 0 2 1]
        xk = [1.0, 2, 3, 4]
        bk = Mk * xk
        Sk = Jabr.SparseMatrixCSC(Mk)
        for m in (:auto, :bunch_kaufman, :bunch_kaufman_supernodal, :bunch_kaufman_reach)
            F = Jabr.ldlt(Sk; method=m)
            @test Jabr.issuccess(F)
            @test Jabr.inertia(F) == (2, 2, 0)
            @test F \ bk ≈ xk
            l, sg = Jabr.logabsdet(F)
            @test l ≈ log(3) + 2 * log(sc)
            @test sg ≈ 1
        end
        @test Jabr.factorize(Sk) \ bk ≈ xk
    end

    # the solves index the RHS 1-based under `@inbounds`: offset axes throw
    ov = _R14OffsetVec([1.0, 2, 3])
    for F in (Jabr.cholesky(A), Jabr.ldlt(A), Jabr.lu(A), Jabr.qr(A))
        @test_throws ArgumentError Jabr.ldiv!(F, ov)
    end
end

@testset "sparse review round 15 regressions" begin
    # The Bunch–Kaufman 2×2 block was scaled by its largest entry: with
    # `|c| ≫ |b|` the scaled `|b/s|²` underflowed and a nonsingular block threw
    # a false `SingularException` (Float32 from `|c/b| ≳ 1e19`)
    for (T, c, B) in ((Float32, 1.0f25, 1.0f30), (Float64, 1e170, 1e200))
        M = T[0 1 0; 1 c B; 0 B 1]
        S = Jabr.SparseMatrixCSC(M)
        for m in (:bunch_kaufman, :bunch_kaufman_reach, :bunch_kaufman_supernodal)
            F = Jabr.ldlt(S; method=m, ordering=:natural)
            @test Jabr.issuccess(F)
            @test Jabr.inertia(F) == (2, 1, 0)
            @test F \ T[0, 1, 0] ≈ T[1, 0, 0]
            l, sg = Jabr.logabsdet(F)
            @test abs(l) < sqrt(eps(T))
            @test sg == -1
        end
    end
    # a tiny/huge but well-conditioned 2×2 (#117)
    for e in (1e-170, 1e-300, 1e300)
        S = Jabr.SparseMatrixCSC([0.0 e; e 0.0])
        for m in (:auto, :bunch_kaufman, :bunch_kaufman_reach, :bunch_kaufman_supernodal)
            F = Jabr.ldlt(S; method=m, ordering=:natural)
            @test F \ [1.0, 0.0] ≈ [0.0, 1 / e]
            @test Matrix(F) ≈ [0.0 e; e 0.0]
        end
    end

    # `condition` of a Bunch–Kaufman factor with a zero-diagonal 2×2 block
    # was `NaN` (`0/0` from the block diagonal); it uses the block eigenvalues
    for m in (:bunch_kaufman, :bunch_kaufman_reach, :bunch_kaufman_supernodal)
        @test Jabr.condition(
            Jabr.ldlt(Jabr.SparseMatrixCSC([0.0 1; 1 0]); method=m, ordering=:natural)
        ) ≈ 1
        @test Jabr.condition(
            Jabr.ldlt(
                Jabr.SparseMatrixCSC([1.0 0 0; 0 0 4; 0 4 0]); method=m, ordering=:natural
            ),
        ) ≈ 4
    end

    # non-finite input is rejected, never indexed with a missing partner (#114)
    Sn = Jabr.SparseMatrixCSC([NaN 1.0; 1.0 1.0])
    for m in (:auto, :bunch_kaufman, :bunch_kaufman_reach, :bunch_kaufman_supernodal)
        @test_throws ArgumentError Jabr.ldlt(Jabr.hermitian(Sn, :U); method=m)
        @test_throws ArgumentError Jabr.ldlt(Sn; method=m)
    end

    # an exactly singular matrix gives a Bunch–Kaufman factor that is not a
    # success (its zero pivots are counted by `inertia`), and solving with it
    # throws instead of returning `Inf`/`NaN` (#116)
    Sz = Jabr.SparseMatrixCSC([1.0 0 0; 0 0 0; 0 0 2.0])
    Z3 = Jabr.SparseMatrixCSC(zeros(3, 3))
    for m in (:auto, :bunch_kaufman, :bunch_kaufman_reach, :bunch_kaufman_supernodal)
        F = Jabr.ldlt(Sz; method=m)
        @test !Jabr.issuccess(F)
        @test Jabr.inertia(F) == (2, 0, 1)
        @test_throws Jabr.SingularException F \ [1.0, 2.0, 3.0]
        @test_throws Jabr.SingularException Jabr.ldlt(Z3; method=m) \ ones(3)
    end

    # a Hermitian view uses the real part of its stored diagonal in every
    # backend (the simplicial/reach Bunch–Kaufman used the complex value, #118)
    for uplo in (:L, :U)
        V = Jabr.hermitian(
            Jabr.SparseMatrixCSC([1], [1], ComplexF64[4.0 + 0.5im], 1, 1), uplo
        )
        for m in
            (:simplicial, :bunch_kaufman, :bunch_kaufman_reach, :bunch_kaufman_supernodal)
            F = Jabr.ldlt(V; method=m)
            @test Matrix(F) ≈ fill(4.0 + 0im, 1, 1)
            @test F \ ComplexF64[1.0] ≈ [0.25 + 0im]
        end
        @test Jabr.cholesky(V) \ ComplexF64[1.0] ≈ [0.25 + 0im]
    end
    Hc = ComplexF64[4 + 0.5im 1 - 1im 0; 1 + 1im 5 2im; 0 -2im 6 - 0.25im]
    Hm = Hermitian(Hc, :L)
    bh = ComplexF64[1, 2im, 3]
    for m in (:bunch_kaufman, :bunch_kaufman_reach)
        @test Jabr.ldlt(Jabr.hermitian(Jabr.SparseMatrixCSC(Hc), :L); method=m) \ bh ≈
            Matrix(Hm) \ bh
    end

    # `cholesky(method = :dense)` validates as the sparse methods (#119)
    Au = Jabr.SparseMatrixCSC([4.0 1.0; 0.0 4.0])
    @test_throws ArgumentError Jabr.cholesky(Au)
    @test_throws ArgumentError Jabr.cholesky(Au; method=:dense)
    @test_throws ArgumentError Jabr.cholesky(
        Jabr.SparseMatrixCSC([4.0 1.0; 2.0 4.0]); method=:dense
    )
    @test_throws ArgumentError Jabr.cholesky(
        Jabr.SparseMatrixCSC(ComplexF64[4.0 + 1im 1.0; 1.0 4.0]); method=:dense
    )
    @test Matrix(Jabr.cholesky(Jabr.hermitian(Au, :U); method=:dense)) ≈ [4.0 1.0; 1.0 4.0]

    # negative shift on the dense paths (#120)
    A2 = Jabr.SparseMatrixCSC([4.0 1.0; 1.0 4.0])
    @test_throws ArgumentError Jabr.lu_factorize(
        Jabr.lu_analyze(A2), A2; method=:dense, shift=-1.0
    )
    @test_throws ArgumentError Jabr.ldlt(A2; method=:dense, shift=-1.0)

    # indexing: repeated rows, Boolean masks, empty axes (#121)
    B = Jabr.SparseMatrixCSC([1.0 2.0 0.0; 3.0 0.0 4.0])
    Bm = Matrix(B)
    for (I1, J1) in (
        ([1, 1], [1, 2]),
        ([2, 1, 2], [3, 1, 1]),
        ([true, false], [1, 2]),
        ([false, true], [true, false, true]),
        (Int[], [1]),
        ([2], Int[]),
    )
        @test Matrix(B[I1, J1]) == Bm[I1, J1]
    end
    @test_throws BoundsError B[[true], [1]]
    @test_throws BoundsError B[[1, 3], [1]]
    @test Jabr.SparseMatrixCSC(0, 3, [1, 1, 1, 1], Int[], Float64[])[:, 1] == Float64[]
    @test Jabr.SparseMatrixCSC(3, 0, [1], Int[], Float64[])[1, :] == Float64[]
    @test_throws BoundsError Jabr.SparseMatrixCSC(0, 3, [1, 1, 1, 1], Int[], Float64[])[
        :, 4
    ]

    # diagonal (and triangular/general) solves check the RHS rows (#122), and
    # `ldiv!` with a matrix RHS uses the sparse structure
    D = Jabr.SparseMatrixCSC([2.0 0 0; 0 3.0 0; 0 0 4.0])
    @test_throws DimensionMismatch D \ ones(4)
    @test_throws DimensionMismatch D \ ones(2)
    @test_throws DimensionMismatch D \ ones(4, 2)
    @test_throws DimensionMismatch Jabr.ldiv!(D, ones(4))
    @test_throws DimensionMismatch Jabr.ldiv!(D, ones(4, 2))
    @test_throws DimensionMismatch Jabr.SparseMatrixCSC(0, 0, [1], Int[], Float64[]) \
        ones(3)
    @test Jabr.ldiv!(D, ones(3, 2)) ≈ repeat([0.5, 1 / 3, 0.25], 1, 2)
    Lt = Jabr.SparseMatrixCSC([2.0 0 0; 1 3 0; 0 1 4])
    Ag = Jabr.SparseMatrixCSC([4.0 1 0; 2 5 1; 0 1 6])
    Bg = [1.0 2; 3 4; 5 6]
    As = Jabr.SparseMatrixCSC([4.0 1 0; 1 4 1; 0 1 4])
    Ai = Jabr.SparseMatrixCSC([0.0 1 0; 1 0 1; 0 1 2])
    for Ms in (Lt, Jabr.SparseMatrixCSC(Matrix(Lt)'), Ag, As, Ai)
        @test Jabr.ldiv!(Ms, copy(Bg)) ≈ Matrix(Ms) \ Bg
        @test_throws DimensionMismatch Jabr.ldiv!(Ms, ones(4, 2))
    end

    # an explicit `method = :simplicial` QR is never rerouted to the
    # supernodal backend, so `parallel = true` throws for every size (#126)
    rng = Random.MersenneTwister(1)
    Mq = rand(rng, 96, 96) + 2I
    Sq = Jabr.SparseMatrixCSC(Mq)
    @test_throws ArgumentError Jabr.qr(Sq; method=:simplicial, parallel=true)
    bq = Mq * ones(96)
    @test Jabr.qr(Sq; method=:simplicial, parallel=:none) \ bq ≈ ones(96)
    @test Jabr.qr(Sq) \ bq ≈ ones(96)
end

@testset "sparse review round 16" begin
    # Bunch–Kaufman: the ratio test `α·rmax²/σ` underflows for a tiny `rmax`;
    # a zero diagonal must not then pass as a (zero) 1×1 pivot
    for T in (Float32, Float64, ComplexF32)
        s = real(T) === Float32 ? 1.0f-30 : 1.0e-170
        M = T[0 s 0; s 0 1; 0 1 1//1000]
        for m in (:bunch_kaufman, :bunch_kaufman_reach, :bunch_kaufman_supernodal)
            F = Jabr.ldlt(Jabr.SparseMatrixCSC(M); method=m, ordering=:natural)
            @test Jabr.inertia(F) == (2, 1, 0)
            @test Matrix(F) ≈ M
            @test all(isfinite, F \ (M * ones(T, 3)))
        end
    end
    # a subnormal 2×2 block: `Inf` multipliers that reach no pivot throw
    # instead of a NaN solve reported as a success
    for T in (Float32, Float64)
        s = nextfloat(zero(T)) * 64
        M = T[0 s 0; s 0 1; 0 1 1//1000]
        for m in (:bunch_kaufman, :bunch_kaufman_reach, :bunch_kaufman_supernodal)
            @test_throws OverflowError Jabr.ldlt(
                Jabr.SparseMatrixCSC(M); method=m, ordering=:natural
            )
        end
    end

    # `A[:, J]`, `A[I, :]`, `A[:, :]` are sparse (as `A[I, J]`)
    B = Jabr.SparseMatrixCSC([1.0 2.0 0.0; 3.0 0.0 4.0])
    Bm = Matrix(B)
    @test B[:, [3, 1]] isa Jabr.SparseMatrixCSC
    @test Matrix(B[:, [3, 1, 3]]) == Bm[:, [3, 1, 3]]
    @test Matrix(B[[2, 2], :]) == Bm[[2, 2], :]
    @test Matrix(B[[false, true], :]) == Bm[[false, true], :]
    @test Matrix(B[:, 1:0]) == Bm[:, 1:0]
    C = B[:, :]
    @test C isa Jabr.SparseMatrixCSC && Matrix(C) == Bm && C.nzval !== B.nzval
    @test_throws BoundsError B[:, [4]]

    # a singular triangular `ldiv!` throws before modifying the RHS
    Ls = Jabr.SparseMatrixCSC([2.0 0 0; 1 0 0; 1 1 4])
    for R in (ones(3), ones(3, 2))
        @test_throws Jabr.SingularException Jabr.ldiv!(Ls, R)
        @test R == ones(size(R))
        @test_throws Jabr.SingularException Jabr.ldiv!(Jabr.SparseMatrixCSC(Matrix(Ls)'), R)
        @test R == ones(size(R))
    end
    @test_throws DimensionMismatch Jabr.ldiv!(Ls, ones(4))
end

@testset "sparse review round 17" begin
    # `istriu(A, k)` as LinearAlgebra: zero below the k-th superdiagonal
    for M in (
        [1.0 2 3; 0 4 5; 0 0 6],
        [0.0 2 3; 0 0 5; 0 0 0],
        [1.0 2; 3 4; 0 5],
        [0.0 1 2 3; 0 0 4 5],
    )
        for A in (Jabr.SparseMatrixCSC(M), Jabr._dense_csc(M)), k in -3:3
            @test Jabr.istriu(A, k) == istriu(M, k)
            @test Jabr.istril(A, k) == istril(M, k)
        end
    end
    # complex `norm(A, Inf)` (the reduction's `init` was complex)
    Z = Jabr.SparseMatrixCSC(ComplexF64[1 0; 3im 2])
    @test Jabr.norm(Z, Inf) == 3.0
    @test Jabr.norm(Jabr.SparseMatrixCSC(zeros(ComplexF64, 2, 2)), Inf) == 0.0

    # `colamd(A; dense = Inf)` keeps every row (was an `InexactError`); a NaN
    # `amd` threshold throws (as `colamd`)
    Rw = Jabr.SparseMatrixCSC(vcat(ones(1, 40), Matrix(1.0I, 40, 40)))
    for d in (Inf, 1e300)
        @test sort(Jabr.colamd(Rw; dense=d)) == 1:40
    end
    @test_throws ArgumentError Jabr.amd(Jabr.SparseMatrixCSC(ones(3, 3)); dense=NaN)

    # #151: determinants of the lazy `transpose(F)` / `F'` wrappers
    for T in (Float64, ComplexF64)
        M = T[1 0; 2 3]
        M = T <: Complex ? M .+ T[1im 0; 0 2im] : M
        N = M + T[0 1; 0 0]
        for F in (
            Jabr.factorize(Jabr.SparseMatrixCSC(M)),
            Jabr.lu(Jabr.SparseMatrixCSC(N)),
            Jabr.lu(Jabr.SparseMatrixCSC(N); method=:klu),
        )
            d = Jabr.det(F)
            @test Jabr.det(transpose(F)) ≈ d
            @test Jabr.det(F') ≈ conj(d)
            @test Jabr.logabsdet(F')[1] ≈ Jabr.logabsdet(F)[1]
            @test Jabr.logabsdet(F')[2] ≈ conj(Jabr.logabsdet(F)[2])
            @test Jabr.logabsdet(transpose(F)) == Jabr.logabsdet(F)
            if T <: Complex
                @test Jabr.logdet(F') ≈ conj(Jabr.logdet(F))
                @test Jabr.logdet(transpose(F)) ≈ Jabr.logdet(F)
            end
        end
    end
    S = Jabr.SparseMatrixCSC([4.0 1; 1 3])
    C = Jabr.cholesky(S)
    @test Jabr.det(transpose(C)) ≈ 11.0

    # #152: transpose/adjoint compositions of the factor wrappers
    A = Jabr.SparseMatrixCSC([1.0 0.2; 0.3 2.0])
    for F in (
        Jabr.lq(A),
        Jabr.lu(A),
        Jabr.lu(A; method=:klu),
        Jabr.factorize(Jabr.SparseMatrixCSC([1.0 0; 2 3])),
    )
        @test transpose(transpose(F)) === F
        @test adjoint(adjoint(F)) === F
        @test transpose(adjoint(F)) === F
        @test adjoint(transpose(F)) === F
    end
    Fc = Jabr.lu(Jabr.SparseMatrixCSC(ComplexF64[1 2im; 0 3]))
    @test transpose(transpose(Fc)) === Fc
    @test_throws ArgumentError transpose(Fc')
    @test_throws ArgumentError adjoint(transpose(Fc))

    # #154 (Julia side): zero, zero-column, tiny and huge right-hand sides
    D2 = Jabr.SparseMatrixCSC([2.0 0; 0 2])
    facts = Any[
        Jabr.cholesky(D2; method=m) for m in (:simplicial, :ngpeyton, :baspacho, :mtl5)
    ]
    append!(
        facts,
        [
            Jabr.ldlt(D2; method=m) for
            m in (:simplicial, :bunch_kaufman, :bunch_kaufman_supernodal)
        ],
    )
    for F in facts,
        b in ([0.0, 0.0], [1e-200, 0.0], [1e200, 0.0], [1e-310, 0.0], [1.0 0.0; 0.0 0.0])

        @test F \ b ≈ b ./ 2
        @test Jabr.ldiv!(F, copy(b)) ≈ b ./ 2
    end
end

@testset "LinearAlgebra det of sparse transpose/adjoint factor wrappers (#151)" begin
    M = ComplexF64[4 1 + im 0; 2 3 1; 0 1 - im 2]
    F = Jabr.lu(Jabr.SparseMatrixCSC(M))
    @test LinearAlgebra.det(F') ≈ conj(det(M))
    @test LinearAlgebra.det(transpose(F)) ≈ det(M)
    @test LinearAlgebra.logabsdet(F')[1] ≈ logabsdet(M)[1]
    @test LinearAlgebra.logdet(transpose(F)) ≈ logdet(M)
end

@testset "sparse review round 18" begin
    # `triu(A, k)` of a dense-backed matrix kept `i <= j + k` (sign of k)
    for M in ([1.0 2 3; 4 5 6; 7 8 9], [1.0 2; 3 4; 5 6], [1.0 2 3 4; 5 6 7 8]), k in -3:3
        for A in (Jabr.SparseMatrixCSC(M), Jabr._dense_csc(M))
            @test Matrix(Jabr.triu(A, k)) == triu(M, k)
            @test Matrix(Jabr.tril(A, k)) == tril(M, k)
        end
    end

    # istril/istriu are value-based (an explicitly stored zero does not count),
    # as the dense twin and SparseArrays; `\` still works on such a matrix
    Z = Jabr.SparseMatrixCSC(2, 2, [1, 3, 5], [1, 2, 1, 2], [1.0, 0.0, 2.0, 3.0])
    @test Jabr.istriu(Z) && istriu(Z)
    @test !Jabr.istril(Z)
    @test Jabr.istril(transpose(Z)) && !Jabr.istriu(transpose(Z))
    @test Jabr.istriu(0 * Jabr.SparseMatrixCSC([1.0 2; 3 4]))
    @test Z \ [3.0, 3.0] ≈ [1.0, 1.0]
    @test Jabr.ldiv!(Z, [3.0, 3.0]) ≈ [1.0, 1.0]
    @test Jabr.ldiv!(Z, [3.0 3.0; 3.0 3.0]) ≈ ones(2, 2)
    @test Jabr.factorize(Z) \ [3.0, 3.0] ≈ [1.0, 1.0]

    # Frobenius norm without overflow/underflow (was Inf / 0.0)
    for s in (1e200, 1e-200), T in (Float64, ComplexF64)
        M = T[s 0; 0 s]
        for A in (Jabr.SparseMatrixCSC(M), Jabr._dense_csc(M))
            @test Jabr.norm(A) ≈ norm(M)
        end
    end
    @test Jabr.norm(Jabr.SparseMatrixCSC(Float32[1.0f30 0; 0 1.0f30])) ≈
        sqrt(2.0f0) * 1.0f30
    @test isnan(Jabr.norm(Jabr.SparseMatrixCSC([NaN 0; 0 Inf])))
    @test Jabr.norm(Jabr.SparseMatrixCSC([Inf 0; 0 1.0])) == Inf
    @test Jabr.norm(Jabr.SparseMatrixCSC(zeros(2, 2))) == 0.0

    # `mul!` with an aliased output throws; a stored Inf times a zero of `x`
    # gives NaN (as the dense product)
    B = Jabr.SparseMatrixCSC([1.0 2; 3 4])
    x = [1.0, 1.0]
    @test_throws ArgumentError Jabr.mul!(x, B, x)
    @test_throws ArgumentError Jabr.mul!(x, B, x, 1.0, 0.0)
    T4 = Jabr.SparseMatrixCSC([1.0 0; 0 1; 1 0; 0 1])
    @test_throws ArgumentError Jabr.mul!(T4.nzval, T4, x)
    @test x == [1.0, 1.0]
    y = Jabr.SparseMatrixCSC([Inf 0; 0 1.0]) * [0.0, 1.0]
    @test isnan(y[1]) && y[2] == 1.0

    # packed dense-backed triangles are tall/square only; a wrong value count
    # throws instead of an `@assert`
    @test_throws ArgumentError Jabr.SparseMatrixCSC(:lower, 2, 4, collect(1.0:2))
    @test_throws ArgumentError Jabr.SparseMatrixCSC(:upper, 2, 3, collect(1.0:6))
    @test_throws ArgumentError Jabr.SparseMatrixCSC(:full, 2, 2, collect(1.0:3))
    @test Matrix(Jabr.SparseMatrixCSC(:lower, 3, 2, collect(1.0:5))) == [1.0 0; 2 4; 3 5]
end

@testset "sparse review round 19" begin
    # `factorize` of a diagonal matrix returns a `SparseTriangular` (a full
    # factorization: `det`, `F'`, `transpose(F)`, LinearAlgebra `ldiv!` on
    # views), not the internal `Diagonal` helper, which lacked them
    for T in (Float64, ComplexF32)
        d = T[2, -4, 8]
        M = Matrix{T}(LinearAlgebra.Diagonal(d))
        F = Jabr.factorize(Jabr.SparseMatrixCSC(M))
        @test F isa Jabr.SparseTriangular
        @test LinearAlgebra.det(F) ≈ prod(d)
        b = T[2, 4, 8]
        @test F \ b ≈ M \ b
        @test F' \ b ≈ M' \ b
        @test transpose(F) \ b ≈ transpose(M) \ b
        B = ones(T, 5, 4)
        LinearAlgebra.ldiv!(F, view(B, 2:4, 1:2:3))
        @test B[2:4, 1] ≈ M \ ones(T, 3)
        @test B[1, :] == ones(T, 4) && B[:, 2] == ones(T, 5)
        @test LinearAlgebra.issuccess(F)
    end

    # an in-place solve with a singular `SparseTriangular` throws before the
    # right-hand side is modified (the substitution overwrote `b` up to the
    # zero pivot)
    for M in ([1.0 0; 1 0], [0.0 1; 0 1])
        F = Jabr.factorize(Jabr.SparseMatrixCSC(M))
        @test F isa Jabr.SparseTriangular
        for b0 in (ones(2), ones(2, 2))
            b = copy(b0)
            @test_throws Jabr.SingularException Jabr.ldiv!(F, b)
            @test b == b0
            @test_throws Jabr.SingularException Jabr.solve!(F, b)
            @test b == b0
        end
    end

    # `condition` of a failed (`check = false`) factor throws the recorded
    # exception, as the other accessors (was a MethodError)
    Fz = Jabr.lu(Jabr.SparseMatrixCSC([1.0 2; 2 4]); check=false)
    @test !Jabr.issuccess(Fz)
    @test_throws Jabr.SingularException Jabr.condition(Fz)
end
