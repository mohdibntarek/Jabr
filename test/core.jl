# Core BLAS-3 kernel tests (Jabr.JuliaBlas3). Included from runtests.jl,
# whose reference helpers (`rand_vec`, `ref_gemm!`, ...) it uses.

@testset "JuliaBlas3" begin
    for T in (Float64, Float32)
        tol = T === Float64 ? 1e-9 : 1e-4
        ws = JB.Workspace(T)

        # GEMM NN with edge sizes, leading dimensions and alpha/beta variants.
        for (m, n, k, ld_pad) in
            ((1, 1, 1, 0), (7, 13, 9, 3), (37, 53, 29, 5), (70, 64, 65, 0))
            lda = k + ld_pad
            ldb = n + ld_pad
            ldc = n + ld_pad
            A = rand_vec(T, m * lda, 10 + m)
            B = rand_vec(T, k * ldb, 20 + n)
            C = rand_vec(T, m * ldc, 30 + k)
            Cref = copy(C)
            JB.gemm_nn!(ws, C, ldc, A, lda, B, ldb, m, n, k, T(1.25), T(0.75))
            ref_gemm!(Cref, ldc, A, lda, B, ldb, m, n, k, T(1.25), T(0.75))
            @test isapprox(C, Cref; atol=tol, rtol=tol)

            C0 = copy(C)
            JB.gemm_nn!(ws, C0, ldc, A, lda, B, ldb, m, n, k, T(0), T(0.5))
            for i in 0:(m - 1), j in 0:(n - 1)
                idx = i * ldc + j + 1
                @test isapprox(C0[idx], T(0.5) * C[idx]; atol=tol, rtol=tol)
            end
        end

        # GEMM NT.
        for (m, n, k, ld_pad) in ((1, 1, 1, 0), (5, 7, 9, 4), (31, 27, 19, 3))
            lda = k + ld_pad
            ldb = k + ld_pad
            ldc = n + ld_pad
            A = rand_vec(T, m * lda, 41 + m)
            B = rand_vec(T, n * ldb, 51 + n)
            C = rand_vec(T, m * ldc, 61 + k)
            Cref = copy(C)
            JB.gemm_nt!(ws, C, ldc, A, lda, B, ldb, m, n, k, T(0.9), T(-0.2))
            ref_gemm_nt!(Cref, ldc, A, lda, B, ldb, m, n, k, T(0.9), T(-0.2))
            @test isapprox(C, Cref; atol=tol, rtol=tol)
        end

        # SYRK lower: upper triangle must remain untouched.
        for (n, k, ld_pad) in ((1, 1, 0), (9, 7, 3), (33, 21, 4), (70, 40, 0))
            lda = k + ld_pad
            ldc = n + ld_pad
            A = rand_vec(T, n * lda, 71 + n)
            C = rand_vec(T, n * ldc, 81 + k)
            upper_before = Dict{Tuple{Int,Int},T}()
            for i in 0:(n - 1), j in (i + 1):(n - 1)
                upper_before[(i, j)] = C[i * ldc + j + 1]
            end
            Cref = copy(C)
            JB.syrk_lower!(ws, C, ldc, A, lda, n, k, T(1.3), T(0.4))
            ref_syrk_lower!(Cref, ldc, A, lda, n, k, T(1.3), T(0.4))
            @test isapprox(C, Cref; atol=tol, rtol=tol)
            for ((i, j), v) in upper_before
                @test C[i * ldc + j + 1] == v
            end
        end

        # TRSM lower/upper solve residuals and alpha scaling.
        for (n, nrhs, ld_pad) in ((1, 1, 0), (7, 3, 2), (33, 9, 3), (70, 13, 0))
            ldl = n + ld_pad
            ldx = nrhs + ld_pad
            L = lower_tri(T, n, 100 + n)
            if ld_pad != 0
                Lpad = zeros(T, n * ldl)
                for i in 0:(n - 1), j in 0:(n - 1)
                    Lpad[i * ldl + j + 1] = L[i * n + j + 1]
                end
                L = Lpad
            end
            X0 = rand_vec(T, n * ldx, 110 + nrhs)
            X = copy(X0)
            alpha = T(0.75)
            JB.trsm_lower!(ws, L, ldl, X, ldx, n, nrhs, alpha)
            worst = 0.0
            for i in 0:(n - 1), c in 0:(nrhs - 1)
                s = zero(T)
                for j in 0:i
                    s += L[i * ldl + j + 1] * X[j * ldx + c + 1]
                end
                orig = alpha * X0[i * ldx + c + 1]
                worst = max(worst, abs(s - orig) / (1 + abs(orig)))
            end
            @test worst <= (T === Float64 ? 1e-13 : 1e-5)

            U = upper_tri(T, n, 120 + n)
            if ld_pad != 0
                Upad = zeros(T, n * ldl)
                for i in 0:(n - 1), j in 0:(n - 1)
                    Upad[i * ldl + j + 1] = U[i * n + j + 1]
                end
                U = Upad
            end
            X = copy(X0)
            JB.trsm_upper!(ws, U, ldl, X, ldx, n, nrhs, alpha)
            worst = 0.0
            for i in 0:(n - 1), c in 0:(nrhs - 1)
                s = zero(T)
                for j in i:(n - 1)
                    s += U[i * ldl + j + 1] * X[j * ldx + c + 1]
                end
                orig = alpha * X0[i * ldx + c + 1]
                worst = max(worst, abs(s - orig) / (1 + abs(orig)))
            end
            @test worst <= (T === Float64 ? 1e-13 : 1e-5)
        end

        # Zero dimensions are valid no-ops.
        @test isempty(JB.gemm_nn!(ws, T[], 1, T[], 1, T[], 1, 0, 0, 0))
        @test isempty(JB.syrk_lower!(ws, T[], 1, T[], 1, 0, 0))
    end
end

@testset "Generic scalars" begin
    T = BigFloat
    tol = big"1e-40"
    ws = JB.Workspace(T, 1)

    # GEMM NN / NT
    for (m, n, k) in ((1, 1, 1), (5, 4, 3), (13, 11, 7))
        A = rand_vec(T, m * k, 10 + m)
        B = rand_vec(T, k * n, 20 + n)
        C = rand_vec(T, m * n, 30 + k)
        Cref = copy(C)
        JB.gemm_nn!(ws, C, n, A, k, B, n, m, n, k, T(1.2), T(-0.3))
        ref_gemm!(Cref, n, A, k, B, n, m, n, k, T(1.2), T(-0.3))
        @test isapprox(C, Cref; atol=tol, rtol=tol)

        Bnt = rand_vec(T, n * k, 40 + n)
        C = rand_vec(T, m * n, 50 + k)
        Cref = copy(C)
        JB.gemm_nt!(ws, C, n, A, k, Bnt, k, m, n, k, T(0.8), T(0.4))
        ref_gemm_nt!(Cref, n, A, k, Bnt, k, m, n, k, T(0.8), T(0.4))
        @test isapprox(C, Cref; atol=tol, rtol=tol)
    end

    # SYRK lower
    n, k = 7, 5
    A = rand_vec(T, n * k, 60)
    C = rand_vec(T, n * n, 61)
    Cref = copy(C)
    JB.syrk_lower!(ws, C, n, A, k, n, k, T(1.1), T(0.6))
    ref_syrk_lower!(Cref, n, A, k, n, k, T(1.1), T(0.6))
    @test isapprox(C, Cref; atol=tol, rtol=tol)

    # TRSM lower / upper
    n, nrhs = 7, 3
    L = lower_tri(T, n, 62)
    X0 = rand_vec(T, n * nrhs, 63)
    X = copy(X0)
    alpha = T(0.75)
    JB.trsm_lower!(ws, L, n, X, nrhs, n, nrhs, alpha)
    for i in 0:(n - 1), c in 0:(nrhs - 1)
        s = zero(T)
        for j in 0:i
            s += L[i * n + j + 1] * X[j * nrhs + c + 1]
        end
        @test abs(s - alpha * X0[i * nrhs + c + 1]) < tol * (1 + abs(s))
    end
    U = upper_tri(T, n, 64)
    X = copy(X0)
    JB.trsm_upper!(ws, U, n, X, nrhs, n, nrhs, alpha)
    for i in 0:(n - 1), c in 0:(nrhs - 1)
        s = zero(T)
        for j in i:(n - 1)
            s += U[i * n + j + 1] * X[j * nrhs + c + 1]
        end
        @test abs(s - alpha * X0[i * nrhs + c + 1]) < tol * (1 + abs(s))
    end
end

@testset "Threaded execution" begin
    for T in (Float64, Float32)
        # Each worker computes whole row blocks in the same order as the
        # serial path, so threaded results must be bitwise identical.
        ws1 = JB.Workspace(T, 1)
        ws4 = JB.Workspace(T, 4)

        # GEMM
        m, n, k = 131, 127, 119
        A = rand_vec(T, m * k, 200 + m)
        B = rand_vec(T, k * n, 210 + n)
        C1 = zeros(T, m * n)
        C4 = zeros(T, m * n)
        JB.gemm_nn!(ws1, C1, n, A, k, B, n, m, n, k, T(1.1), T(0); threads=1)
        JB.gemm_nn!(ws4, C4, n, A, k, B, n, m, n, k, T(1.1), T(0); threads=4)
        @test C1 == C4

        # SYRK
        nn, kk = 137, 61
        A2 = rand_vec(T, nn * kk, 220)
        S1 = rand_vec(T, nn * nn, 221)
        S4 = copy(S1)
        JB.syrk_lower!(ws1, S1, nn, A2, kk, nn, kk, T(1.2), T(0.5); threads=1)
        JB.syrk_lower!(ws4, S4, nn, A2, kk, nn, kk, T(1.2), T(0.5); threads=4)
        @test S1 == S4

        # TRSM (trailing GEMM updates span several MC blocks, so threads run)
        n2, nrhs = 3 * JB.NB_TRSM + 7, 13
        L = lower_tri(T, n2, 230)
        U = upper_tri(T, n2, 231)
        X0 = rand_vec(T, n2 * nrhs, 232)
        X1 = copy(X0)
        X4 = copy(X0)
        JB.trsm_lower!(ws1, L, n2, X1, nrhs, n2, nrhs, T(1); threads=1)
        JB.trsm_lower!(ws4, L, n2, X4, nrhs, n2, nrhs, T(1); threads=4)
        @test X1 == X4
        X1 = copy(X0)
        X4 = copy(X0)
        JB.trsm_upper!(ws1, U, n2, X1, nrhs, n2, nrhs, T(1); threads=1)
        JB.trsm_upper!(ws4, U, n2, X4, nrhs, n2, nrhs, T(1); threads=4)
        @test X1 == X4

        # Thread-argument validation
        @test_throws ArgumentError JB.gemm_nn!(
            ws1, C1, n, A, k, B, n, m, n, k, T(1), T(0); threads=4
        )
        @test_throws ArgumentError JB.gemm_nn!(
            ws4, C1, n, A, k, B, n, m, n, k, T(1), T(0); threads=0
        )
    end

    # Generic scalar path also accepts threaded workspaces.
    T = BigFloat
    ws1 = JB.Workspace(T, 1)
    ws4 = JB.Workspace(T, 4)
    m, n, k = 7, 5, 3
    A = rand_vec(T, m * k, 250)
    B = rand_vec(T, k * n, 251)
    C1 = zeros(T, m * n)
    C4 = zeros(T, m * n)
    JB.gemm_nn!(ws1, C1, n, A, k, B, n, m, n, k, T(1), T(0); threads=1)
    JB.gemm_nn!(ws4, C4, n, A, k, B, n, m, n, k, T(1), T(0); threads=4)
    @test C1 == C4

    # Left TRSM/TRMM strips must not depend on the thread count, including
    # complex types whose strip width (e.g. 24 columns over 3 threads) is not
    # a multiple of the widest diagonal-block kernel.
    for T in (Float64, ComplexF64, ComplexF32), trmm in (false, true), uplo in ('L', 'U')
        m2 = 150
        A = rand_vec(T, m2 * m2, 260)
        for i in 0:(m2 - 1)
            A[i * m2 + i + 1] += T(4)
        end
        for nrhs in (24, 40, 70)
            X0 = rand_vec(T, m2 * nrhs, 261)
            Xs = map((1, 2, 3, 4)) do nt
                X = copy(X0)
                f = trmm ? JB.trmm! : JB.trsm!
                f(
                    JB.Workspace(T, nt),
                    A,
                    m2,
                    X,
                    nrhs,
                    m2,
                    nrhs,
                    one(T);
                    side='L',
                    uplo=uplo,
                    threads=nt,
                )
                X
            end
            @test all(==(Xs[1]), Xs)
        end
    end
end

@testset "Direct GEMM with transposed B is independent of the workspace" begin
    # Workspaces with more threads have larger B buffers; the direct path
    # must not switch to the packed kernel (different rounding) based on it,
    # including when n*k exceeds the smallest buffer (column-blocked staging).
    # Tall narrow shapes take the direct kernel's row split.
    for T in (Float64, Float32),
        (m, n, k) in
        ((15, 1856, 600), (33, 517, 257), (2, 3000, 1500), (4099, 5, 600), (30001, 1, 300))

        A = rand_vec(T, m * k, 270)
        B = rand_vec(T, n * k, 271)
        Cs = map((1, 2, 3, 4)) do nt
            C = fill(T(NaN), m * n)
            JB.gemm!(
                JB.Workspace(T, nt),
                C,
                n,
                A,
                k,
                B,
                k,
                m,
                n,
                k,
                one(T),
                zero(T);
                transa='N',
                transb='T',
                threads=nt,
            )
            C
        end
        @test all(==(Cs[1]), Cs)
        Cref = zeros(T, m * n)
        ref_gemm!(
            Cref,
            n,
            A,
            k,
            [B[j * k + p + 1] for p in 0:(k - 1) for j in 0:(n - 1)],
            n,
            m,
            n,
            k,
            one(T),
            zero(T),
        )
        @test isapprox(Cs[1], Cref; rtol=sqrt(eps(T)))
    end
end

@testset "Workspace sizes do not depend on the runtime AVX-512 flag" begin
    # A Workspace can be built before `__init__` sets `_HAS_AVX512` (e.g. at
    # precompile time) and then used on an AVX-512 host, so its sizes must
    # already fit the widest packed panels.
    old = JB._HAS_AVX512[]
    sizes(flag) =
        try
            JB._HAS_AVX512[] = flag
            [
                JB._b_need(T, mt) for T in (Float64, Float32, ComplexF64, ComplexF32) for
                mt in (1, 3, 8)
            ]
        finally
            JB._HAS_AVX512[] = old
        end
    @test sizes(false) == sizes(true)
    for T in (Float64, Float32), mt in (1, 8)
        @test JB._b_need(T, mt) >= JB._kc_bpack(T) * (JB._nc_bpack(T) + mt * JB._bpnr(T))
        @test JB._b_need(T, mt) >= JB._kcp(T) * mt * JB._tri_segcols(T)
    end
end

@testset "Direct NN GEMM stages B with a power-of-two leading dimension" begin
    # A 4 KiB row stride hits L1 set conflicts; the direct path copies B to
    # the workspace with a padded stride and must agree with the reference
    # for serial and threaded calls. The shape is large enough to skip the
    # small-matrix fast path and to make threaded calls split B into staged
    # column panels per worker (`_direct_gemm_threaded_staged!`); m and n
    # leave row and column tails after the 9-row / full-panel tiles.
    for T in (Float64, Float32)
        ldb = T === Float64 ? 512 : 1024
        m, n, k = 200, 232, 64
        A = rand_vec(T, m * k, 272)
        B = rand_vec(T, k * ldb, 273)
        C0 = rand_vec(T, m * n, 274)
        Cs = map((1, 2, 4)) do nt
            C = copy(C0)
            JB.gemm!(
                JB.Workspace(T, nt),
                C,
                n,
                A,
                k,
                B,
                ldb,
                m,
                n,
                k,
                T(1.25),
                T(-0.5);
                threads=nt,
            )
            C
        end
        @test all(==(Cs[1]), Cs)
        Cref = copy(C0)
        ref_gemm!(Cref, n, A, k, B, ldb, m, n, k, T(1.25), T(-0.5))
        @test isapprox(Cs[1], Cref; rtol=sqrt(eps(T)))
    end
end

@testset "Packed-B direct-A GEMM is bitwise identical across thread counts" begin
    # Above the direct-kernel work limit, the real GEMM path packs B and reads
    # A directly. Its rounding must not depend on the worker partition or
    # workspace sizing, including when n spans more than one packed N block.
    # `threads` is capped at Threads.nthreads(), so a single-threaded run only
    # checks the serial result against the reference.
    nts = Threads.nthreads() < 2 ? (1,) : (1, 2, 3, 4, 6, 8)
    Threads.nthreads() < 2 &&
        @test_skip "thread-count identity needs JULIA_NUM_THREADS >= 2"
    # The tall-narrow cases have 5 NR panels, so their row-group grid only
    # runs with 6+ threads (the grid itself is unit-tested below).
    Threads.nthreads() < 6 &&
        @test_skip "tall-narrow row groups need JULIA_NUM_THREADS >= 6"
    # The last two cases are tall and narrow (5 NR panels): with more threads
    # than panels the workers also split rows.
    # Every size exceeds the direct-kernel work limit (2^27/2^28 multiply-adds
    # with AVX-512), so the packed-B/direct-A path is the one under test.
    for (T, m, n, k) in (
        (Float64, 512, 503, 600),
        (Float32, 512, 505, 1100),
        (Float64, 128, 2101, 600),
        (Float32, 128, 2063, 1100),
        (Float64, 6007, 4 * JB._bpnr(Float64) + 3, 1100),
        (Float32, 6007, 4 * JB._bpnr(Float32) + 5, 1100),
    )
        @test m * n * k > JB._direct_work_limit(T)
        # One workspace per thread count (they differ in size; the result must
        # not), reused across calls.
        wss = Dict(nt => JB.Workspace(T, nt) for nt in nts)
        for transb in ('N', 'T')
            transa = 'N'
            lda = k
            ldb = transb == 'N' ? n : k
            A = rand_vec(T, m * lda, 280)
            B = rand_vec(T, transb == 'N' ? k * ldb : n * ldb, 281)
            # The reference product A*op(B) is computed once (in Float64) and
            # combined with each alpha/beta below.
            P = zeros(Float64, m * n)
            (transb == 'N' ? ref_gemm! : ref_gemm_nt!)(
                P, n, Float64.(A), lda, Float64.(B), ldb, m, n, k, 1.0, 0.0
            )
            # alpha == 1 compiles a separate kernel specialization, and
            # beta == 0 must overwrite C (filled with NaN) rather than scale it.
            for (alpha, beta) in ((T(1.3), T(-0.4)), (one(T), zero(T)), (T(0.7), one(T)))
                C0 = iszero(beta) ? fill(T(NaN), m * n) : rand_vec(T, m * n, 282)
                Cs = map(nts) do nt
                    C = copy(C0)
                    JB.gemm!(
                        wss[nt],
                        C,
                        n,
                        A,
                        lda,
                        B,
                        ldb,
                        m,
                        n,
                        k,
                        alpha,
                        beta;
                        transa=transa,
                        transb=transb,
                        threads=nt,
                    )
                    C
                end
                @test all(==(Cs[1]), Cs)
                Cref = if iszero(beta)
                    Float64(alpha) .* P
                else
                    Float64(alpha) .* P .+ Float64(beta) .* Float64.(C0)
                end
                @test isapprox(Float64.(Cs[1]), Cref; rtol=sqrt(eps(T)))
            end
        end
    end
end

@testset "GEMMT with a transposed A takes the direct-A path bitwise" begin
    # Column-major GEMMT/SYRK (LDLT and Cholesky trailing updates) reads its
    # first operand transposed; the packed-B/direct-A kernels read it as ATR.
    # Results must not depend on the thread count.
    nts = Threads.nthreads() < 2 ? (1,) : (1, 2, 3, 4)
    for T in (Float64, Float32), (m, k) in ((300, 32), (257, 70)), uplo in (:L, :U)
        A = reshape(rand_vec(T, m * k, 290), m, k)
        W = reshape(rand_vec(T, m * k, 291), m, k)
        C0 = reshape(rand_vec(T, m * m, 292), m, m)
        Cs = map(nts) do nt
            C = Jabr.Julia.ColMajorMatrix(copy(C0))
            Jabr.gemmt!(
                C,
                Jabr.Julia.ColMajorMatrix(A),
                transpose(Jabr.Julia.ColMajorMatrix(W)),
                -one(T),
                one(T);
                uplo=uplo,
                threads=nt,
                ws=JB.Workspace(T, nt),
            )
            Matrix(C)
        end
        @test all(==(Cs[1]), Cs)
        R = Float64.(C0) .- Float64.(A) * transpose(Float64.(W))
        tri =
            uplo === :L ? [i >= j for i in 1:m, j in 1:m] : [i <= j for i in 1:m, j in 1:m]
        @test isapprox(Float64.(Cs[1])[tri], R[tri]; rtol=sqrt(eps(T)))
        @test Cs[1][.!tri] == C0[.!tri]
    end
end

@testset "Packed-B direct-A worker grid" begin
    # Grids for every worker count and block width the path can see: column
    # groups x row groups never exceed the workers, per-worker B slots fit
    # the buffer (NC_bpack/NR + nw panels), and no grid has more column
    # groups than panels. Narrow blocks with at least twice as many workers
    # as panels and enough rows must split rows (less work per worker than
    # one full-height column group per panel).
    for T in (Float64, Float32)
        npmax = JB._nc_bpack(T) ÷ JB._bpnr(T)
        @test npmax >= 4
        nfail = 0
        for nw in 1:64, panels in 1:npmax, rowtiles in (1, 3, 1000)
            cap = npmax + nw
            ncg, nrg = JB._bpack_grid(nw, panels, rowtiles, cap)
            ok =
                1 <= ncg <= min(nw, panels) &&
                1 <= nrg &&
                ncg * nrg <= nw &&
                ncg * nrg * cld(panels, ncg) <= cap
            if nw >= 2 * panels && rowtiles >= nw
                ok &= cld(panels, ncg) * cld(rowtiles, nrg) < rowtiles
            end
            nfail += !ok
        end
        @test nfail == 0
        @test JB._bpack_grid(8, 5, 1000, npmax + 8) == (1, 8)
        @test JB._bpack_grid(8, 5, 1, npmax + 8) == (5, 1)
        @test JB._bpack_grid(4, 256, 1000, npmax + 4) == (4, 1)
    end
end

@testset "Parallel worker dispatch" begin
    nmax = max(2, min(Threads.nthreads(), 8))
    # Every share index runs exactly once, for varying worker counts.
    ok = true
    for rep in 1:2000
        nw = 2 + rep % (nmax - 1)
        hits = zeros(Int, nw)
        JB._run_parallel_workers(nw, t -> (hits[t + 1] += 1))
        ok &= all(==(1), hits)
    end
    @test ok
    # Errors propagate only after every other share has finished, both on
    # the pooled path (main thread) and the spawned-task fallback.
    function failing_run(nw, bad)
        finished = Threads.Atomic{Int}(0)
        err = try
            JB._run_parallel_workers(nw, t -> begin
                    t == bad && error("share $t failed")
                    s = 0.0
                    for i in 1:2_000_000
                        s += sqrt(i)
                    end
                    s > 0 && Threads.atomic_add!(finished, 1)
                end)
            nothing
        catch e
            e
        end
        return err, finished[]
    end
    for bad in (0, 1)
        # Both paths rethrow the share's own exception (not a wrapper).
        err, finished = failing_run(nmax, bad)
        @test err isa ErrorException
        @test finished == nmax - 1
        err, finished = fetch(Threads.@spawn failing_run(nmax, bad))
        @test err isa ErrorException
        @test finished == nmax - 1
    end
end

@testset "TRSM alpha = 0 zero-fills X for every scalar type" begin
    for T in (Float64, Float32, Float16, BigFloat)
        ws = JB.Workspace(T, 1)
        n, nrhs = 3, 2
        L = T[2, 0, 0, 1, 3, 0, 1, 1, 4]
        for f in (JB.trsm_lower!, JB.trsm_upper!)
            X = T[NaN, Inf, -Inf, 1, NaN, 2]
            f(ws, L, n, X, nrhs, n, nrhs, T(0))
            @test all(iszero, X)
        end
    end
end

@testset "Non-contiguous inputs take the generic path" begin
    for T in (Float64, Float32)
        ws = JB.Workspace(T, 1)
        m, n, k = 9, 7, 5
        A = rand_vec(T, m * k, 300)
        B = rand_vec(T, k * n, 301)
        Abuf = zeros(T, 2 * m * k)
        Abuf[1:2:end] .= A
        Av = view(Abuf, 1:2:length(Abuf))
        Cref = zeros(T, m * n)
        C = zeros(T, m * n)
        ref_gemm!(Cref, n, A, k, B, n, m, n, k, one(T), zero(T))
        JB.gemm_nn!(ws, C, n, Av, k, B, n, m, n, k)
        @test isapprox(C, Cref; rtol=sqrt(eps(T)))

        # Strided output buffer.
        Cbuf = zeros(T, 3 * m * n)
        Cv = view(Cbuf, 1:3:length(Cbuf))
        JB.gemm_nn!(ws, Cv, n, A, k, B, n, m, n, k)
        @test isapprox(collect(Cv), Cref; rtol=sqrt(eps(T)))
        @test all(iszero, Cbuf[2:3:end]) && all(iszero, Cbuf[3:3:end])

        # Contiguous views still work (and may use the SIMD path).
        C .= 0
        JB.gemm_nn!(ws, view(C, 1:length(C)), n, view(A, :), k, B, n, m, n, k)
        @test isapprox(C, Cref; rtol=sqrt(eps(T)))
    end
end

@testset "Complex scalars use the packed path" begin
    T = ComplexF64
    ws = JB.Workspace(T, 1)
    m, n, k = 4, 3, 5
    A = T[complex(sin(i), cos(i)) for i in 1:(m * k)]
    B = T[complex(cos(i), sin(2i)) for i in 1:(k * n)]
    C = zeros(T, m * n)
    Cref = zeros(T, m * n)
    ref_gemm!(Cref, n, A, k, B, n, m, n, k, one(T), zero(T))
    JB.gemm_nn!(ws, C, n, A, k, B, n, m, n, k)          # default alpha/beta
    @test isapprox(C, Cref; rtol=1e-12)
    JB.gemm_nn!(ws, C, n, A, k, B, n, m, n, k, T(2, 1), T(0))
    @test isapprox(C, T(2, 1) .* Cref; rtol=1e-12)

    nn, nrhs = 4, 2
    L = zeros(T, nn * nn)
    for i in 0:(nn - 1), j in 0:i
        L[i * nn + j + 1] = i == j ? T(3, 1) : T(0.1 * (i + j), 0.2)
    end
    Xt = T[complex(i, -i) for i in 1:(nn * nrhs)]
    X = zeros(T, nn * nrhs)
    for i in 0:(nn - 1), c in 0:(nrhs - 1), j in 0:i
        X[i * nrhs + c + 1] += L[i * nn + j + 1] * Xt[j * nrhs + c + 1]
    end
    JB.trsm_lower!(ws, L, nn, X, nrhs, nn, nrhs)
    @test isapprox(X, Xt; rtol=1e-12)
end

@testset "TRSM validates threads even for empty problems" begin
    ws = JB.Workspace(Float64, 1)
    @test_throws ArgumentError JB.trsm_lower!(
        ws, [1.0], 1, Float64[], 1, 0, 1, 1.0; threads=0
    )
    @test_throws ArgumentError JB.trsm_upper!(
        ws, [1.0], 1, Float64[], 1, 0, 1, 1.0; threads=2
    )
end
