#!/usr/bin/env julia
# Compare Jabr's BLAS-3 kernels (Julia and Zig) with other matmul/BLAS-3
# libraries (permissively licensed ones, plus Intel MKL) under one protocol. Benchmark-only: none of these
# libraries is a dependency of Jabr itself.
#
# Setup (once, from the repository root):
#   julia --project=benchmark/compare -e 'using Pkg; Pkg.instantiate()'
# Run (Julia threads must cover the largest --threads entry; Octavian and
# Tullio only run when the thread count equals Threads.nthreads()):
#   julia -t4 --project=benchmark/compare benchmark/compare/compare.jl \
#       [--suite=default|full|small] [--threads=1,4] [--types=f64,f32] \
#       [--libs=name,...] [--min-ms=50] [--rounds=5] [--out=results.tsv]
#       [--cool=auto|off|<°C>]   (cooldown before each measurement, see ../cooldown.jl)
#
# External runners are built on demand: Jabr Zig (`zig build bench` in
# native/, needs `zig` 0.17+ or $JABR_ZIG) and faer (`cargo build --release`
# in benchmark/compare/faer_bench, with RUSTFLAGS=-C target-cpu=native).
# Missing toolchains skip that library with a note.
#
# Protocol (identical in every adapter, including the Zig and faer runners):
# one warm-up call, a sampled accuracy check (64 entries recomputed in Float64,
# scaled by the sum of absolute products), then `rounds` timed samples of
# `reps` back-to-back calls, `reps` calibrated (by doubling) so a sample takes
# about `min-ms`
# (capped at 64 for TRSM, whose in-place right-hand side is restored before
# each sample, outside the timer). Reported time = the fastest sample; the
# median is in the TSV. For each case the libraries run one after another
# (starting from a rotating library, external runners one case per process),
# each after a thermal cooldown and a short pause so idle-spinning worker
# threads don't overlap.

using LinearAlgebra
using Libdl
using Printf
using Jabr.JuliaBlas3
using blis_jll, MKL_jll, blasfeo_jll, oneDNN_jll, XNNPACK_jll, PThreadPool_jll
using CompilerSupportLibraries_jll
using Octavian
using LoopVectorization, Tullio
using StaticArrays

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(@__DIR__, "..", "cooldown.jl"))

# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

struct Case
    op::Symbol   # :gemm_nn, :gemm_nt, :syrk_lower, :trsm_lower, :trsm_upper
    m::Int       # gemm: m; syrk: n; trsm: triangle size n
    n::Int       # gemm: n; syrk: n; trsm: right-hand sides
    k::Int       # gemm/syrk: k; trsm: 0
end

flops(c::Case) =
    if c.op in (:gemm_nn, :gemm_nt)
        2.0 * c.m * c.n * c.k
    elseif c.op == :syrk_lower
        1.0 * c.n * c.n * c.k
    else
        1.0 * c.m * c.m * c.n
    end

label(c::Case) =
    if c.op in (:gemm_nn, :gemm_nt)
        (c.m == c.n == c.k ? "$(c.m)³" : "$(c.m)×$(c.n)×$(c.k)")
    elseif c.op == :syrk_lower
        "$(c.n)×$(c.k)"
    else
        "$(c.m)×$(c.n)"
    end

function suite(name)
    gemm(ns) = [Case(op, n, n, n) for op in (:gemm_nn, :gemm_nt) for n in ns]
    if name == "small"
        return gemm((8, 16, 32, 64))
    elseif name == "default"
        return [
            gemm((128, 256, 512, 1024));
            [
                Case(:syrk_lower, n, n, k) for
                (n, k) in ((256, 128), (512, 256), (1024, 512))
            ];
            [
                Case(op, n, r, 0) for op in (:trsm_lower, :trsm_upper) for
                (n, r) in ((512, 64), (1024, 128))
            ]
        ]
    elseif name == "full"
        return [
            gemm((128, 256, 512, 1024, 2048));
            [
                Case(:syrk_lower, n, n, k) for
                (n, k) in ((256, 128), (512, 256), (1024, 512), (2048, 1024))
            ];
            [
                Case(op, n, r, 0) for op in (:trsm_lower, :trsm_upper) for
                (n, r) in ((512, 64), (1024, 128), (2048, 256))
            ]
        ]
    end
    return error("unknown --suite=$name (expected small, default or full)")
end

# ---------------------------------------------------------------------------
# Problem data (column-major logical matrices) and the shared accuracy check
# ---------------------------------------------------------------------------

mutable struct Lcg
    s::UInt64
end
function next!(r::Lcg)
    r.s = r.s * 0x5851f42d4c957f2d + 0x14057b7ef767814f
    return (r.s >> 11) / 9007199254740992.0
end
below!(r::Lcg, n) = min(n - 1, floor(Int, next!(r) * n)) + 1   # 1-based

rnd(::Type{T}, r, rows, cols) where {T} = T[next!(r) - 0.5 for _ in 1:rows, _ in 1:cols]

function triangular(::Type{T}, n, lower) where {T}
    r = Lcg(4)
    M = zeros(T, n, n)
    for i in 1:n, j in 1:n
        keep = lower ? j <= i : j >= i
        M[i, j] = if i == j
            T(1 + next!(r))
        elseif keep
            T((next!(r) - 0.5) / n)
        else
            zero(T)
        end
    end
    return M
end

# A, B for GEMM (B is k×n for NN, n×k for NT), A for SYRK, T and X0 for TRSM.
function problem(::Type{T}, c::Case) where {T}
    r = Lcg(1)
    if c.op == :gemm_nn
        return (A=rnd(T, r, c.m, c.k), B=rnd(T, r, c.k, c.n))
    elseif c.op == :gemm_nt
        return (A=rnd(T, r, c.m, c.k), B=rnd(T, r, c.n, c.k))
    elseif c.op == :syrk_lower
        return (A=rnd(T, r, c.n, c.k),)
    else
        return (T=triangular(T, c.m, c.op == :trsm_lower), X0=rnd(T, Lcg(5), c.m, c.n))
    end
end

# `get(i, j)` returns logical result entry (i, j), 1-based.
function check(c::Case, P, get)
    r = Lcg(99)
    worst = 0.0
    for _ in 1:64
        got = ref = scale = 0.0
        if c.op in (:gemm_nn, :gemm_nt)
            i, j = below!(r, c.m), below!(r, c.n)
            for p in 1:c.k
                prod =
                    Float64(P.A[i, p]) * Float64(c.op == :gemm_nn ? P.B[p, j] : P.B[j, p])
                ref += prod
                scale += abs(prod)
            end
            got = Float64(get(i, j))
        elseif c.op == :syrk_lower
            i = below!(r, c.n)
            j = below!(r, i)
            for p in 1:c.k
                prod = Float64(P.A[i, p]) * Float64(P.A[j, p])
                ref += prod
                scale += abs(prod)
            end
            got = Float64(get(i, j))
        else
            i, col = below!(r, c.m), below!(r, c.n)
            for j in (c.op == :trsm_lower ? (1:i) : (i:c.m))
                prod = Float64(P.T[i, j]) * Float64(get(j, col))
                got += prod
                scale += abs(prod)
            end
            ref = Float64(P.X0[i, col])
            scale += abs(ref)
        end
        err = abs(got - ref) / max(scale, floatmin(Float64))
        worst = max(worst, isnan(err) ? Inf : err)
    end
    return worst
end

tolerance(::Type{Float64}) = 1e-10
tolerance(::Type{Float32}) = 1e-4

rowmajor(M::AbstractMatrix) = vec(permutedims(M))

# A runner: `call()` runs the operation once; `restore()` resets in-place
# inputs; `get(i, j)` reads the result; `prepare()`/`release()` set and reset
# the library's thread count around its samples; `cleanup()` frees resources.
struct Runner{F,R,G,P,Q,C}
    call::F
    restore::R
    get::G
    prepare::P
    release::Q
    cleanup::C
end
const noop = () -> nothing
function Runner(call, restore, get; prepare=noop, release=noop, cleanup=noop)
    return Runner(call, restore, get, prepare, release, cleanup)
end

# ---------------------------------------------------------------------------
# Adapters. Each returns a Runner, or a String saying why it can't run.
# ---------------------------------------------------------------------------

istrsm(c) = c.op in (:trsm_lower, :trsm_upper)

# --- Jabr (Julia): row-major flat buffers -----------------------------------
function jabr_julia(::Type{T}, c::Case, P, t) where {T}
    ws = Workspace(T, t)
    m, n, k = c.m, c.n, c.k
    if c.op in (:gemm_nn, :gemm_nt)
        # Keep branch-local names distinct: reassigning `a` or `C` in another
        # branch would box the captured variables and penalize every call.
        a_g, b_g = rowmajor(P.A), rowmajor(P.B)
        C_g = zeros(T, m * n)
        call_g = if c.op == :gemm_nn
            (() -> gemm_nn!(ws, C_g, n, a_g, k, b_g, n, m, n, k; threads=t))
        else
            (() -> gemm_nt!(ws, C_g, n, a_g, k, b_g, k, m, n, k; threads=t))
        end
        return Runner(call_g, noop, (i, j) -> C_g[(i - 1) * n + j])
    elseif c.op == :syrk_lower
        a_s = rowmajor(P.A)
        C_s = zeros(T, n * n)
        return Runner(
            () -> syrk_lower!(ws, C_s, n, a_s, k, n, k; threads=t),
            noop,
            (i, j) -> C_s[(i - 1) * n + j],
        )
    else
        L_t = rowmajor(P.T)
        x0_t = rowmajor(P.X0)
        X_t = copy(x0_t)
        f_t = c.op == :trsm_lower ? trsm_lower! : trsm_upper!
        return Runner(
            () -> f_t(ws, L_t, m, X_t, n, m, n; threads=t),
            () -> copyto!(X_t, x0_t),
            (i, j) -> X_t[(i - 1) * n + j],
        )
    end
end

# --- OpenBLAS (Julia's LinearAlgebra.BLAS): column-major --------------------
function openblas(::Type{T}, c::Case, P, t) where {T}
    prep = () -> BLAS.set_num_threads(t)
    rel = () -> BLAS.set_num_threads(1)
    if c.op in (:gemm_nn, :gemm_nt)
        A, B = P.A, P.B
        C = zeros(T, c.m, c.n)
        tb = c.op == :gemm_nn ? 'N' : 'T'
        return Runner(
            () -> BLAS.gemm!('N', tb, one(T), A, B, zero(T), C),
            noop,
            (i, j) -> C[i, j];
            prepare=prep,
            release=rel,
        )
    elseif c.op == :syrk_lower
        A = P.A
        C = zeros(T, c.n, c.n)
        return Runner(
            () -> BLAS.syrk!('L', 'N', one(T), A, zero(T), C),
            noop,
            (i, j) -> C[i, j];
            prepare=prep,
            release=rel,
        )
    else
        Tm = P.T
        X0 = P.X0
        X = copy(X0)
        ul = c.op == :trsm_lower ? 'L' : 'U'
        return Runner(
            () -> BLAS.trsm!('L', ul, 'N', 'N', one(T), Tm, X),
            () -> copyto!(X, X0),
            (i, j) -> X[i, j];
            prepare=prep,
            release=rel,
        )
    end
end

# --- ILP64 Fortran BLAS: BLIS (blis_jll) and MKL (MKL_jll), column-major ----
# Both export the 64-bit-integer Fortran interface (BLIS as `dgemm_64_`, MKL as
# `dgemm_64`); one generated set of wrappers per library feeds `ilp64_blas`.
const libblis = blis_jll.blis_path
const libmkl = MKL_jll.libmkl_rt
for (pfx, lib, sfx) in ((:blis, libblis, "_64_"), (:mkl, libmkl, "_64")),
    (T, ch) in ((Float64, "d"), (Float32, "s"))

    g, s, tr = (Symbol(ch, op, sfx) for op in ("gemm", "syrk", "trsm"))
    gemm!, syrk!, trsm! = (Symbol(pfx, op) for op in (:_gemm!, :_syrk!, :_trsm!))
    @eval begin
        $gemm!(ta, tb, m, n, k, alpha::$T, A, lda, B, ldb, beta::$T, C, ldc) = ccall(
            ($(QuoteNode(g)), $lib),
            Cvoid,
            (
                Ref{UInt8},
                Ref{UInt8},
                Ref{Int64},
                Ref{Int64},
                Ref{Int64},
                Ref{$T},
                Ptr{$T},
                Ref{Int64},
                Ptr{$T},
                Ref{Int64},
                Ref{$T},
                Ptr{$T},
                Ref{Int64},
                Clong,
                Clong,
            ),
            ta,
            tb,
            m,
            n,
            k,
            alpha,
            A,
            lda,
            B,
            ldb,
            beta,
            C,
            ldc,
            1,
            1,
        )
        $syrk!(uplo, tr, n, k, alpha::$T, A, lda, beta::$T, C, ldc) = ccall(
            ($(QuoteNode(s)), $lib),
            Cvoid,
            (
                Ref{UInt8},
                Ref{UInt8},
                Ref{Int64},
                Ref{Int64},
                Ref{$T},
                Ptr{$T},
                Ref{Int64},
                Ref{$T},
                Ptr{$T},
                Ref{Int64},
                Clong,
                Clong,
            ),
            uplo,
            tr,
            n,
            k,
            alpha,
            A,
            lda,
            beta,
            C,
            ldc,
            1,
            1,
        )
        $trsm!(side, uplo, ta, diag, m, n, alpha::$T, A, lda, B, ldb) = ccall(
            ($(QuoteNode(tr)), $lib),
            Cvoid,
            (
                Ref{UInt8},
                Ref{UInt8},
                Ref{UInt8},
                Ref{UInt8},
                Ref{Int64},
                Ref{Int64},
                Ref{$T},
                Ptr{$T},
                Ref{Int64},
                Ptr{$T},
                Ref{Int64},
                Clong,
                Clong,
                Clong,
                Clong,
            ),
            side,
            uplo,
            ta,
            diag,
            m,
            n,
            alpha,
            A,
            lda,
            B,
            ldb,
            1,
            1,
            1,
            1,
        )
    end
end
blis_threads!(t) = ccall((:bli_thread_set_num_threads, libblis), Cvoid, (Int64,), t)
mkl_threads!(t) = ccall((:MKL_Set_Num_Threads, libmkl), Cvoid, (Cint,), t)

function blis(::Type{T}, c::Case, P, t) where {T}
    return ilp64_blas(T, c, P, t, blis_gemm!, blis_syrk!, blis_trsm!, blis_threads!)
end
function mkl(::Type{T}, c::Case, P, t) where {T}
    return ilp64_blas(T, c, P, t, mkl_gemm!, mkl_syrk!, mkl_trsm!, mkl_threads!)
end

function ilp64_blas(::Type{T}, c::Case, P, t, gemm!, syrk!, trsm!, threads!) where {T}
    prep = () -> threads!(t)
    rel = () -> threads!(1)
    m, n, k = c.m, c.n, c.k
    if c.op in (:gemm_nn, :gemm_nt)
        A, B = P.A, P.B
        C = zeros(T, m, n)
        call = if c.op == :gemm_nn
            (() -> gemm!(UInt8('N'), UInt8('N'), m, n, k, one(T), A, m, B, k, zero(T), C, m))
        else
            (() -> gemm!(UInt8('N'), UInt8('T'), m, n, k, one(T), A, m, B, n, zero(T), C, m))
        end
        return Runner(call, noop, (i, j) -> C[i, j]; prepare=prep, release=rel)
    elseif c.op == :syrk_lower
        A = P.A
        C = zeros(T, n, n)
        return Runner(
            () -> syrk!(UInt8('L'), UInt8('N'), n, k, one(T), A, n, zero(T), C, n),
            noop,
            (i, j) -> C[i, j];
            prepare=prep,
            release=rel,
        )
    else
        Tm = P.T
        X0 = P.X0
        X = copy(X0)
        ul = UInt8(c.op == :trsm_lower ? 'L' : 'U')
        return Runner(
            () -> trsm!(UInt8('L'), ul, UInt8('N'), UInt8('N'), m, n, one(T), Tm, m, X, m),
            () -> copyto!(X, X0),
            (i, j) -> X[i, j];
            prepare=prep,
            release=rel,
        )
    end
end

# --- BLASFEO (blasfeo_jll, native panel-major API): single-threaded ---------
# struct blasfeo_[ds]mat for LA_HIGH_PERFORMANCE + MF_PANELMAJ builds.
struct BlasfeoMat{T}
    mem::Ptr{T}
    pA::Ptr{T}
    dA::Ptr{T}
    m::Cint
    n::Cint
    pm::Cint
    cn::Cint
    use_dA::Cint
    memsize::Cint
end
@assert sizeof(BlasfeoMat{Float64}) == 48
const libblasfeo = blasfeo_jll.blasfeo_path

# Allocates a panel-major matrix (64-byte aligned memory) and packs M into it.
function blasfeo_matrix(M::Matrix{T}) where {T}
    m, n = size(M)
    sz = if T === Float64
        ccall((:blasfeo_memsize_dmat, libblasfeo), Csize_t, (Cint, Cint), m, n)
    else
        ccall((:blasfeo_memsize_smat, libblasfeo), Csize_t, (Cint, Cint), m, n)
    end
    buf = Vector{UInt8}(undef, sz + 64)
    ptr = Ptr{Cvoid}((UInt(pointer(buf)) + 63) & ~UInt(63))
    ref = Ref{BlasfeoMat{T}}()
    if T === Float64
        ccall(
            (:blasfeo_create_dmat, libblasfeo),
            Cvoid,
            (Cint, Cint, Ref{BlasfeoMat{T}}, Ptr{Cvoid}),
            m,
            n,
            ref,
            ptr,
        )
        ccall(
            (:blasfeo_pack_dmat, libblasfeo),
            Cvoid,
            (Cint, Cint, Ptr{T}, Cint, Ref{BlasfeoMat{T}}, Cint, Cint),
            m,
            n,
            M,
            m,
            ref,
            0,
            0,
        )
    else
        ccall(
            (:blasfeo_create_smat, libblasfeo),
            Cvoid,
            (Cint, Cint, Ref{BlasfeoMat{T}}, Ptr{Cvoid}),
            m,
            n,
            ref,
            ptr,
        )
        ccall(
            (:blasfeo_pack_smat, libblasfeo),
            Cvoid,
            (Cint, Cint, Ptr{T}, Cint, Ref{BlasfeoMat{T}}, Cint, Cint),
            m,
            n,
            M,
            m,
            ref,
            0,
            0,
        )
    end
    return (ref=ref, buf=buf, m=m, n=n)
end
function blasfeo_unpack(x, ::Type{T}) where {T}
    M = zeros(T, x.m, x.n)
    if T === Float64
        ccall(
            (:blasfeo_unpack_dmat, libblasfeo),
            Cvoid,
            (Cint, Cint, Ref{BlasfeoMat{T}}, Cint, Cint, Ptr{T}, Cint),
            x.m,
            x.n,
            x.ref,
            0,
            0,
            M,
            x.m,
        )
    else
        ccall(
            (:blasfeo_unpack_smat, libblasfeo),
            Cvoid,
            (Cint, Cint, Ref{BlasfeoMat{T}}, Cint, Cint, Ptr{T}, Cint),
            x.m,
            x.n,
            x.ref,
            0,
            0,
            M,
            x.m,
        )
    end
    return M
end
for (T, p) in ((Float64, "d"), (Float32, "s"))
    G = BlasfeoMat{T}
    @eval begin
        # D = beta*C + alpha*A*B (nn) or alpha*A*Bᵀ (nt); C = D here.
        blasfeo_gemm!(::Val{:nn}, m, n, k, A, B, C, ::Type{$T}) = ccall(
            ($(QuoteNode(Symbol("blasfeo_", p, "gemm_nn"))), libblasfeo),
            Cvoid,
            (
                Cint,
                Cint,
                Cint,
                $T,
                Ref{$G},
                Cint,
                Cint,
                Ref{$G},
                Cint,
                Cint,
                $T,
                Ref{$G},
                Cint,
                Cint,
                Ref{$G},
                Cint,
                Cint,
            ),
            m,
            n,
            k,
            one($T),
            A,
            0,
            0,
            B,
            0,
            0,
            zero($T),
            C,
            0,
            0,
            C,
            0,
            0,
        )
        blasfeo_gemm!(::Val{:nt}, m, n, k, A, B, C, ::Type{$T}) = ccall(
            ($(QuoteNode(Symbol("blasfeo_", p, "gemm_nt"))), libblasfeo),
            Cvoid,
            (
                Cint,
                Cint,
                Cint,
                $T,
                Ref{$G},
                Cint,
                Cint,
                Ref{$G},
                Cint,
                Cint,
                $T,
                Ref{$G},
                Cint,
                Cint,
                Ref{$G},
                Cint,
                Cint,
            ),
            m,
            n,
            k,
            one($T),
            A,
            0,
            0,
            B,
            0,
            0,
            zero($T),
            C,
            0,
            0,
            C,
            0,
            0,
        )
        blasfeo_syrk_ln!(n, k, A, C, ::Type{$T}) = ccall(
            ($(QuoteNode(Symbol("blasfeo_", p, "syrk_ln"))), libblasfeo),
            Cvoid,
            (
                Cint,
                Cint,
                $T,
                Ref{$G},
                Cint,
                Cint,
                Ref{$G},
                Cint,
                Cint,
                $T,
                Ref{$G},
                Cint,
                Cint,
                Ref{$G},
                Cint,
                Cint,
            ),
            n,
            k,
            one($T),
            A,
            0,
            0,
            A,
            0,
            0,
            zero($T),
            C,
            0,
            0,
            C,
            0,
            0,
        )
        # D·Aᵀ = alpha·B (D, B: m×n) with A lower (rltn) / upper (rutn),
        # non-unit: the right-side kernels BLASFEO optimizes.
        blasfeo_trsm!(::Val{:lower}, m, n, A, B, D, ::Type{$T}) = ccall(
            ($(QuoteNode(Symbol("blasfeo_", p, "trsm_rltn"))), libblasfeo),
            Cvoid,
            (Cint, Cint, $T, Ref{$G}, Cint, Cint, Ref{$G}, Cint, Cint, Ref{$G}, Cint, Cint),
            m,
            n,
            one($T),
            A,
            0,
            0,
            B,
            0,
            0,
            D,
            0,
            0,
        )
        blasfeo_trsm!(::Val{:upper}, m, n, A, B, D, ::Type{$T}) = ccall(
            ($(QuoteNode(Symbol("blasfeo_", p, "trsm_rutn"))), libblasfeo),
            Cvoid,
            (Cint, Cint, $T, Ref{$G}, Cint, Cint, Ref{$G}, Cint, Cint, Ref{$G}, Cint, Cint),
            m,
            n,
            one($T),
            A,
            0,
            0,
            B,
            0,
            0,
            D,
            0,
            0,
        )
    end
end

function blasfeo(::Type{T}, c::Case, P, t) where {T}
    t == 1 || return "single-threaded library"
    # The blasfeo_jll Windows DLL crashes in its Float32 GEMM_NT kernel (e.g.
    # 16x16x16); the Float64 kernels work, so keep those and skip f32 here.
    Sys.iswindows() &&
        T === Float32 &&
        return "blasfeo_jll Windows Float32 kernels crash; skipped"
    m, n, k = c.m, c.n, c.k
    # Operands are packed to panel-major once, outside the timer (BLASFEO's
    # intended usage); results are unpacked only for the accuracy check.
    if c.op in (:gemm_nn, :gemm_nt)
        A = blasfeo_matrix(P.A)
        B = blasfeo_matrix(P.B)
        C = blasfeo_matrix(zeros(T, m, n))
        v = Val(c.op == :gemm_nn ? :nn : :nt)
        res = Ref{Matrix{T}}()
        return Runner(
            () -> blasfeo_gemm!(v, m, n, k, A.ref, B.ref, C.ref, T),
            noop,
            (i, j) -> (isassigned(res) || (res[] = blasfeo_unpack(C, T)); res[][i, j]),
        )
    elseif c.op == :syrk_lower
        A = blasfeo_matrix(P.A)
        C = blasfeo_matrix(zeros(T, n, n))
        res = Ref{Matrix{T}}()
        return Runner(
            () -> blasfeo_syrk_ln!(n, k, A.ref, C.ref, T),
            noop,
            (i, j) -> (isassigned(res) || (res[] = blasfeo_unpack(C, T)); res[][i, j]),
        )
    else
        # T·X = B is solved as Xᵀ·Tᵀ = Bᵀ with BLASFEO's optimized right-side
        # kernels (its left-side llnn/lunn variants are ~10× slower in this
        # build). Out of place (D separate from B), so nothing needs restoring.
        A = blasfeo_matrix(P.T)
        B = blasfeo_matrix(Matrix(transpose(P.X0)))
        D = blasfeo_matrix(zeros(T, n, m))
        v = Val(c.op == :trsm_lower ? :lower : :upper)
        res = Ref{Matrix{T}}()
        return Runner(
            () -> blasfeo_trsm!(v, n, m, A.ref, B.ref, D.ref, T),
            noop,
            (i, j) -> (isassigned(res) || (res[] = blasfeo_unpack(D, T)); res[][j, i]),
        )
    end
end

# --- oneDNN (dnnl_sgemm, row-major, Float32 only) ---------------------------
const libdnnl = oneDNN_jll.libdnnl_path
function omp_threads!(t)
    return ccall(
        (:omp_set_num_threads, CompilerSupportLibraries_jll.libgomp), Cvoid, (Cint,), t
    )
end

function onednn(::Type{T}, c::Case, P, t) where {T}
    T === Float32 || return "dnnl_sgemm is Float32-only"
    c.op in (:gemm_nn, :gemm_nt) || return "no $(c.op) primitive"
    m, n, k = c.m, c.n, c.k
    a, b = rowmajor(P.A), rowmajor(P.B)
    C = zeros(T, m * n)
    tb, ldb = c.op == :gemm_nn ? (UInt8('N'), n) : (UInt8('T'), k)
    call =
        () -> begin
            st = ccall(
                (:dnnl_sgemm, libdnnl),
                Cint,
                (
                    UInt8,
                    UInt8,
                    Int64,
                    Int64,
                    Int64,
                    Float32,
                    Ptr{Float32},
                    Int64,
                    Ptr{Float32},
                    Int64,
                    Float32,
                    Ptr{Float32},
                    Int64,
                ),
                UInt8('N'),
                tb,
                m,
                n,
                k,
                1.0f0,
                a,
                k,
                b,
                ldb,
                0.0f0,
                C,
                n,
            )
            st == 0 || error("dnnl_sgemm failed with status $st")
            nothing
        end
    return Runner(
        call,
        noop,
        (i, j) -> C[(i - 1) * n + j];
        prepare=() -> omp_threads!(t),
        release=() -> omp_threads!(1),
    )
end

# --- XNNPACK (fully-connected operator, row-major, Float32 only) ------------
const libxnnpack = XNNPACK_jll.libxnnpack_path
const libpthreadpool = PThreadPool_jll.libpthreadpool_path
const XNN_FLAG_TRANSPOSE_WEIGHTS = UInt32(1)
const xnn_ready = Ref(false)

function xnnpack(::Type{T}, c::Case, P, t) where {T}
    T === Float32 || return "fully-connected operator is Float32-only here"
    c.op in (:gemm_nn, :gemm_nt) || return "no $(c.op) operator"
    if !xnn_ready[]
        st = ccall((:xnn_initialize, libxnnpack), Cint, (Ptr{Cvoid},), C_NULL)
        st == 0 || return "xnn_initialize failed ($st)"
        xnn_ready[] = true
    end
    m, n, k = c.m, c.n, c.k
    # Y[m×n] = X[m×k] · Wᵀ with W stored [out=n][in=k] (gemm_nt), or W
    # stored [in=k][out=n] with XNN_FLAG_TRANSPOSE_WEIGHTS (gemm_nn).
    x = rowmajor(P.A)
    w = rowmajor(P.B)
    y = zeros(T, m * n)
    flags = c.op == :gemm_nn ? XNN_FLAG_TRANSPOSE_WEIGHTS : UInt32(0)
    op = Ref{Ptr{Cvoid}}(C_NULL)
    st = ccall(
        (:xnn_create_fully_connected_nc_f32, libxnnpack),
        Cint,
        (
            Csize_t,
            Csize_t,
            Csize_t,
            Csize_t,
            Ptr{Float32},
            Ptr{Float32},
            Float32,
            Float32,
            UInt32,
            Ref{Ptr{Cvoid}},
        ),
        k,
        n,
        k,
        n,
        w,
        C_NULL,
        -Inf32,
        Inf32,
        flags,
        op,
    )
    st == 0 || return "xnn_create_fully_connected_nc_f32 failed ($st)"
    pool = if t == 1
        C_NULL
    else
        ccall((:pthreadpool_create, libpthreadpool), Ptr{Cvoid}, (Csize_t,), t)
    end
    st = ccall(
        (:xnn_setup_fully_connected_nc_f32, libxnnpack),
        Cint,
        (Ptr{Cvoid}, Csize_t, Ptr{Float32}, Ptr{Float32}, Ptr{Cvoid}),
        op[],
        m,
        x,
        y,
        pool,
    )
    st == 0 || return "xnn_setup_fully_connected_nc_f32 failed ($st)"
    call =
        () -> begin
            s = ccall(
                (:xnn_run_operator, libxnnpack),
                Cint,
                (Ptr{Cvoid}, Ptr{Cvoid}),
                op[],
                pool,
            )
            s == 0 || error("xnn_run_operator failed ($s)")
            nothing
        end
    cleanup =
        () -> begin
            GC.@preserve x y nothing
            ccall((:xnn_delete_operator, libxnnpack), Cint, (Ptr{Cvoid},), op[])
            pool == C_NULL || ccall(
                (:pthreadpool_destroy, libpthreadpool), Cvoid, (Ptr{Cvoid},), pool
            )
            nothing
        end
    return Runner(call, noop, (i, j) -> y[(i - 1) * n + j]; cleanup)
end

# --- libxsmm (JIT small-GEMM kernels; optional, built from source) ----------
# Set JABR_LIBXSMM to a libxsmm.so (e.g. release 1.17 built with
# `make STATIC=0 BLAS=0`). The kernel is JIT-generated once per shape
# (libxsmm_[ds]mmdispatch) and called directly, libxsmm's intended usage.
const LIBXSMM = get(ENV, "JABR_LIBXSMM", "")
const LIBXSMM_GEMM_FLAG_TRANS_B = Cint(2)

function libxsmm(::Type{T}, c::Case, P, t) where {T}
    isempty(LIBXSMM) && return "set JABR_LIBXSMM to a libxsmm.so"
    c.op in (:gemm_nn, :gemm_nt) || return "GEMM only"
    t == 1 || return "single-threaded kernels"
    m, n, k = c.m, c.n, c.k
    lib = Libdl.dlopen(LIBXSMM)
    disp = Libdl.dlsym(lib, T === Float64 ? :libxsmm_dmmdispatch : :libxsmm_smmdispatch)
    flags = Ref(c.op == :gemm_nn ? Cint(0) : LIBXSMM_GEMM_FLAG_TRANS_B)
    ldb = Ref(Cint(c.op == :gemm_nn ? k : n))
    kern = ccall(
        disp,
        Ptr{Cvoid},
        (
            Cint,
            Cint,
            Cint,
            Ptr{Cint},
            Ref{Cint},
            Ptr{Cint},
            Ref{T},
            Ref{T},
            Ref{Cint},
            Ptr{Cint},
        ),
        m,
        n,
        k,
        C_NULL,
        ldb,
        C_NULL,
        one(T),
        zero(T),
        flags,
        C_NULL,
    )
    kern == C_NULL && return "no JIT kernel for some shapes (e.g. $(label(c)) $(c.op))"
    A, B = P.A, P.B
    C = zeros(T, m, n)
    return Runner(
        () -> ccall(kern, Cvoid, (Ptr{T}, Ptr{T}, Ptr{T}), A, B, C), noop, (i, j) -> C[i, j]
    )
end

# --- Octavian (pure-Julia GEMM on Julia threads) ----------------------------
function octavian(::Type{T}, c::Case, P, t) where {T}
    c.op in (:gemm_nn, :gemm_nt) || return "GEMM only"
    t == 1 ||
        t == Threads.nthreads() ||
        return "uses all $(Threads.nthreads()) Julia threads"
    A = P.A
    B = c.op == :gemm_nn ? P.B : transpose(P.B)
    C = zeros(T, c.m, c.n)
    call = if t == 1
        (() -> Octavian.matmul_serial!(C, A, B))
    else
        (() -> Octavian.matmul!(C, A, B))
    end
    return Runner(call, noop, (i, j) -> C[i, j])
end

# --- Tullio + LoopVectorization (generated loops on Julia threads) ----------
tullio_nn!(C, A, B) = @tullio C[i, j] = A[i, p] * B[p, j]
tullio_nt!(C, A, B) = @tullio C[i, j] = A[i, p] * B[j, p]
tullio_nn_serial!(C, A, B) = @tullio C[i, j] = A[i, p] * B[p, j] threads = false
tullio_nt_serial!(C, A, B) = @tullio C[i, j] = A[i, p] * B[j, p] threads = false

function tullio(::Type{T}, c::Case, P, t) where {T}
    c.op in (:gemm_nn, :gemm_nt) || return "GEMM only"
    t == 1 ||
        t == Threads.nthreads() ||
        return "uses all $(Threads.nthreads()) Julia threads"
    A, B = P.A, P.B
    C = zeros(T, c.m, c.n)
    f = if c.op == :gemm_nn
        (t == 1 ? tullio_nn_serial! : tullio_nn!)
    else
        (t == 1 ? tullio_nt_serial! : tullio_nt!)
    end
    return Runner(() -> f(C, A, B), noop, (i, j) -> C[i, j])
end

# --- StaticArrays (fixed-size, small matrices only) -------------------------
function staticarrays(::Type{T}, c::Case, P, t) where {T}
    c.op in (:gemm_nn, :gemm_nt) || return "GEMM only"
    t == 1 || return "single-threaded"
    max(c.m, c.n, c.k) <= 32 || return "small sizes only (≤ 32)"
    A = Ref(SMatrix{c.m,c.k,T}(P.A))
    B = c.op == :gemm_nn ? Ref(SMatrix{c.k,c.n,T}(P.B)) : Ref(SMatrix{c.n,c.k,T}(P.B))
    out = Ref(c.op == :gemm_nn ? A[] * B[] : A[] * transpose(B[]))
    call = if c.op == :gemm_nn
        (() -> (out[]=A[] * B[]; nothing))
    else
        (() -> (out[]=A[] * transpose(B[]); nothing))
    end
    return Runner(call, noop, (i, j) -> out[][i, j])
end

const INPROCESS = [
    ("Jabr (Julia)", jabr_julia),
    ("OpenBLAS", openblas),
    ("BLIS", blis),
    ("MKL", mkl),
    ("BLASFEO", blasfeo),
    ("Octavian", octavian),
    ("Tullio", tullio),
    ("StaticArrays", staticarrays),
    ("oneDNN", onednn),
    ("XNNPACK", xnnpack),
    ("libxsmm", libxsmm),
]
const EXTERNAL = ["Jabr (Zig)", "faer"]
const ALL_LIBS = [first.(INPROCESS); EXTERNAL]

# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

function sample(r::Runner, reps)
    r.restore()
    t0 = time_ns()
    for _ in 1:reps
        r.call()
    end
    return (time_ns() - t0) / reps / 1e6
end

function measure(r::Runner, c::Case, P, ::Type{T}, min_ms, rounds) where {T}
    r.prepare()
    try
        r.restore()
        r.call()                    # warm-up on fresh inputs
        err = check(c, P, r.get)
        # Calibration: double reps until a sample takes at least min_ms/2.
        cap = istrsm(c) ? 64 : 10^6
        reps = 1
        one = sample(r, reps)
        while one * reps < min_ms / 2 && reps < cap
            reps = min(2reps, cap)
            one = sample(r, reps)
        end
        reps = clamp(ceil(Int, min_ms / max(one, 1e-9)), 1, cap)
        GC.gc(false)
        samples = [sample(r, reps) for _ in 1:rounds]
        sort!(samples)
        return (
            reps=reps,
            min_ms=samples[1],
            median_ms=samples[(rounds + 1) ÷ 2] / 2 + samples[rounds ÷ 2 + 1] / 2,
            err=err,
        )
    finally
        r.release()
        r.cleanup()
    end
end

# ---------------------------------------------------------------------------
# External runners (Jabr Zig, faer)
# ---------------------------------------------------------------------------

function tool(env, name)
    p = get(ENV, env, "")
    !isempty(p) && return p
    p = Sys.which(name)
    return p === nothing ? "" : p
end

function build_external(libs)
    bins = Dict{String,String}()
    if "Jabr (Zig)" in libs
        zig = tool("JABR_ZIG", "zig")
        if isempty(zig)
            @warn "zig not found (set JABR_ZIG); skipping Jabr (Zig)"
        else
            run(
                Cmd(`$zig build bench -Doptimize=ReleaseFast`; dir=joinpath(ROOT, "native"))
            )
            bins["Jabr (Zig)"] = joinpath(ROOT, "native", "zig-out", "bin", "bench_cases")
        end
    end
    if "faer" in libs
        cargo = tool("CARGO", "cargo")
        if isempty(cargo)
            @warn "cargo not found; skipping faer"
        else
            dir = joinpath(@__DIR__, "faer_bench")
            run(
                addenv(
                    Cmd(`$cargo build --release --quiet`; dir),
                    "RUSTFLAGS" => "-C target-cpu=native",
                ),
            )
            bins["faer"] = joinpath(dir, "target", "release", "faer_bench")
        end
    end
    return bins
end

typetag(::Type{Float64}) = "f64"
typetag(::Type{Float32}) = "f32"

function run_external(bin, cases, ::Type{T}, t, min_ms, rounds) where {T}
    args = ["$(c.op):$(typetag(T)):$t:$(c.m):$(c.n):$(c.k)" for c in cases]
    out = read(`$bin --min-ms=$min_ms --rounds=$rounds $args`, String)
    rows = Dict{Tuple{Symbol,Int,Int,Int},Any}()
    for line in split(chomp(out), '\n')[2:end]
        f = split(line, '\t')
        rows[(Symbol(f[1]), parse(Int, f[4]), parse(Int, f[5]), parse(Int, f[6]))] = (
            reps=parse(Int, f[7]),
            min_ms=parse(Float64, f[8]),
            median_ms=parse(Float64, f[9]),
            err=parse(Float64, f[10]),
        )
    end
    return rows
end

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

function parse_args(args)
    opts = Dict(
        "suite" => "default",
        "threads" => "1,$(Threads.nthreads())",
        "types" => "f64,f32",
        "libs" => join(ALL_LIBS, ","),
        "min-ms" => "50",
        "rounds" => "5",
        "out" => "",
        "cool" => "auto",
    )
    for a in args
        m = match(r"^--([a-z-]+)=(.*)$", a)
        (m === nothing || !haskey(opts, m[1])) && error("unknown argument: $a")
        opts[m[1]] = m[2]
    end
    threads = unique(parse.(Int, split(opts["threads"], ',')))
    all(t -> 1 <= t <= Threads.nthreads(), threads) || error(
        "--threads entries must be in 1..$(Threads.nthreads()) (start Julia with more threads)",
    )
    types = map(split(opts["types"], ',')) do s
        if s == "f64"
            Float64
        elseif s == "f32"
            Float32
        else
            error("unknown type $s")
        end
    end
    libs = String.(strip.(split(opts["libs"], ',')))
    for l in libs
        l in ALL_LIBS || error("unknown library '$l' (known: $(join(ALL_LIBS, ", ")))")
    end
    rounds = parse(Int, opts["rounds"])
    1 <= rounds <= 64 || error("--rounds must be in 1..64")
    return (
        suite=suite(opts["suite"]),
        suite_name=opts["suite"],
        threads,
        types,
        libs,
        min_ms=parse(Float64, opts["min-ms"]),
        rounds,
        out=opts["out"],
        cool=opts["cool"],
    )
end

function openblas_version()
    lib = BLAS.get_config().loaded_libs[1].libname
    cfg = unsafe_string(
        ccall(
            Libdl.dlsym(Libdl.dlopen(lib), BLAS.@blasfunc(openblas_get_config)),
            Ptr{UInt8},
            (),
        ),
    )
    m = match(r"OpenBLAS ([0-9.]+)", cfg)
    return m === nothing ? cfg : m[1]
end

function versions()
    return Dict(
        "Jabr (Julia)" => "this repository",
        "Jabr (Zig)" => "this repository",
        "OpenBLAS" => openblas_version(),
        "BLIS" => string(pkgversion(blis_jll)),
        "MKL" => string(pkgversion(MKL_jll)),
        "BLASFEO" => string(pkgversion(blasfeo_jll)),
        "Octavian" => string(pkgversion(Octavian)),
        "Tullio" => string(pkgversion(Tullio)),
        "StaticArrays" => string(pkgversion(StaticArrays)),
        "oneDNN" => string(pkgversion(oneDNN_jll)),
        "XNNPACK" => string(pkgversion(XNNPACK_jll)),
        "faer" => "0.22 (Cargo.lock)",
        "libxsmm" => isempty(LIBXSMM) ? "not configured" : "from JABR_LIBXSMM",
    )
end

function main(args)
    o = parse_args(args)
    bins = build_external(o.libs)
    BLAS.set_num_threads(1)
    blis_threads!(1)
    omp_threads!(1)
    results = []
    skipped = Dict{String,Set{String}}()
    cool = cool_config(o.cool)
    @info "cooldown: $(cool.description)"
    # Every library measures a case back to back with the others (external
    # runners get one case per process), starting from a rotating library,
    # after cooling down: measuring one library's whole suite and then the
    # next one's let thermal throttling favor whichever ran first.
    libs = vcat(
        [(name, adapter) for (name, adapter) in INPROCESS if name in o.libs],
        [(name, bin) for (name, bin) in bins],
    )
    ci = 0
    for t in o.threads, T in o.types
        @info "threads=$t $(T)"
        for c in o.suite
            P = problem(T, c)
            ci += 1
            for li in 0:(length(libs) - 1)
                name, runner = libs[mod(ci + li, length(libs)) + 1]
                if runner isa String
                    cooldown(cool)
                    rows = run_external(runner, [c], T, t, o.min_ms, o.rounds)
                    haskey(rows, (c.op, c.m, c.n, c.k)) ||
                        error("$name produced no row for $c")
                    push!(results, (lib=name, case=c, T, t, rows[(c.op, c.m, c.n, c.k)]...))
                    continue
                end
                r = runner(T, c, P, t)
                if r isa String
                    push!(get!(skipped, name, Set{String}()), r)
                    continue
                end
                cooldown(cool)
                res = measure(r, c, P, T, o.min_ms, o.rounds)
                push!(results, (lib=name, case=c, T, t, res...))
                sleep(0.05)   # let idle worker threads stop spinning
            end
        end
    end
    bad = filter(r -> !(r.err <= tolerance(r.T)), results)
    for r in bad
        @warn "accuracy check failed" r.lib r.case r.T r.t r.err
    end
    if !isempty(o.out)
        open(o.out, "w") do io
            println(
                io,
                "lib\top\ttype\tthreads\tm\tn\tk\treps\tmin_ms\tmedian_ms\tgflops\tmax_rel_err",
            )
            for r in results
                @printf(
                    io,
                    "%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%.6f\t%.6f\t%.2f\t%.3e\n",
                    r.lib,
                    r.case.op,
                    typetag(r.T),
                    r.t,
                    r.case.m,
                    r.case.n,
                    r.case.k,
                    r.reps,
                    r.min_ms,
                    r.median_ms,
                    flops(r.case) / (r.min_ms * 1e6),
                    r.err
                )
            end
        end
    end
    print_markdown(stdout, o, results, skipped)
    isempty(bad) || exit(1)
    return nothing
end

function print_markdown(io, o, results, skipped)
    vers = versions()
    println(
        io,
        "Machine: ",
        Sys.cpu_info()[1].model,
        ", ",
        Sys.CPU_THREADS,
        " hardware threads; Julia ",
        VERSION,
        " with ",
        Threads.nthreads(),
        " threads; suite `",
        o.suite_name,
        "`, --min-ms=",
        o.min_ms,
        ", --rounds=",
        o.rounds,
        ", --cool=",
        o.cool,
        ".\n",
    )
    libs = [l for l in ALL_LIBS if l in o.libs && any(r -> r.lib == l, results)]
    println(io, "Versions: ", join(["$l $(vers[l])" for l in libs], "; "), ".\n")
    for t in o.threads, T in o.types
        rs = filter(r -> r.t == t && r.T == T, results)
        isempty(rs) && continue
        cols = [l for l in libs if any(r -> r.lib == l, rs)]
        println(
            io,
            "### ",
            t,
            t == 1 ? " thread " : " threads ",
            T,
            " (GFLOP/s, higher is better)\n",
        )
        println(io, "| Kernel | Size | ", join(cols, " | "), " |")
        println(io, "|---|---|", repeat("---:|", length(cols)))
        for c in o.suite
            cell = Dict(r.lib => r for r in rs if r.case == c)
            gf = Dict(
                l => flops(c) / (r.min_ms * 1e6) for (l, r) in cell if r.err <= tolerance(T)
            )
            best = isempty(gf) ? 0.0 : maximum(values(gf))
            vals = map(cols) do l
                haskey(cell, l) || return "—"
                haskey(gf, l) || return "✗"
                s = @sprintf("%.1f", gf[l])
                return gf[l] == best ? "**$s**" : s
            end
            println(io, "| ", c.op, " | ", label(c), " | ", join(vals, " | "), " |")
        end
        println(io)
    end
    if !isempty(skipped)
        println(io, "Not run (— in the tables):\n")
        for l in ALL_LIBS
            haskey(skipped, l) || continue
            println(io, "- **", l, "**: ", join(sort(collect(skipped[l])), "; "))
        end
        println(io)
    end
end

main(ARGS)
