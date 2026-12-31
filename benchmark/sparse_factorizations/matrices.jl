# Deterministic sparse matrix generators shared by the sparse factorization
# benchmarks.  Every engine consumes the same SparseArrays matrix for a case.
#
# Usage from a benchmark script: `include(joinpath(@__DIR__, "matrices.jl"))`.

using LinearAlgebra
using SparseArrays

function _dense_spd_matrix(nn::Int)
    M = zeros(Float64, nn, nn)
    st = UInt64(0x123456789abcdef)
    for j in 1:nn, i in 1:j
        st = st * UInt64(0x5851f42d4c957f2d) + UInt64(0x14057b7ef767814f)
        u = (st >> 11) / 9007199254740992.0 - 0.5
        v = 0.02 * u
        if i == j
            M[i, i] = 4.0 + v
        else
            M[i, j] = v
            M[j, i] = v
        end
    end
    for i in 1:nn
        M[i, i] = sum(abs, M[i, :]) + nn
    end
    return sparse(M)
end

function _dense_indef_smf_matrix(nn::Int)
    M = zeros(Float64, nn, nn)
    st = UInt64(0x9e3779b97f4a7c15)
    for j in 1:nn, i in 1:j
        st = st * 6364136223846793005 + 1442695040888963407
        u = (st >> 11) / 9007199254740992.0 - 0.5
        v = 0.03 * u
        if i == j
            M[i, i] = v
        else
            M[i, j] = v
            M[j, i] = v
        end
    end
    for i in 1:nn
        s = sum(abs, M[i, :]) + 1.0
        M[i, i] = (i <= nn ÷ 2 ? -s : s) + 0.1 * i
    end
    return sparse(M)
end

function build_matrix(family::String, N::Int)
    if family == "lap2d"
        n = N * N
        I = Int[]
        J = Int[]
        V = Float64[]
        idx2 = (i, j) -> (j - 1) * N + i
        for j in 1:N, i in 1:N
            c = idx2(i, j)
            push!(I, c)
            push!(J, c)
            push!(V, 4.0)
            if i > 1
                push!(I, idx2(i - 1, j))
                push!(J, c)
                push!(V, -1.0)
            end
            if i < N
                push!(I, idx2(i + 1, j))
                push!(J, c)
                push!(V, -1.0)
            end
            if j > 1
                push!(I, idx2(i, j - 1))
                push!(J, c)
                push!(V, -1.0)
            end
            if j < N
                push!(I, idx2(i, j + 1))
                push!(J, c)
                push!(V, -1.0)
            end
        end
        return sparse(I, J, V, n, n)
    elseif family == "lap3d"
        n = N * N * N
        I = Int[]
        J = Int[]
        V = Float64[]
        idx3 = (x, y, z) -> x + N * ((y - 1) + N * (z - 1))
        for z in 1:N, y in 1:N, x in 1:N
            c = idx3(x, y, z)
            push!(I, c)
            push!(J, c)
            push!(V, 6.0)
            if x > 1
                push!(I, idx3(x - 1, y, z))
                push!(J, c)
                push!(V, -1.0)
            end
            if x < N
                push!(I, idx3(x + 1, y, z))
                push!(J, c)
                push!(V, -1.0)
            end
            if y > 1
                push!(I, idx3(x, y - 1, z))
                push!(J, c)
                push!(V, -1.0)
            end
            if y < N
                push!(I, idx3(x, y + 1, z))
                push!(J, c)
                push!(V, -1.0)
            end
            if z > 1
                push!(I, idx3(x, y, z - 1))
                push!(J, c)
                push!(V, -1.0)
            end
            if z < N
                push!(I, idx3(x, y, z + 1))
                push!(J, c)
                push!(V, -1.0)
            end
        end
        return sparse(I, J, V, n, n)
    elseif family == "conv2d"
        n = N * N
        I = Int[]
        J = Int[]
        V = Float64[]
        idxc = (i, j) -> (j - 1) * N + i
        for j in 1:N, i in 1:N
            c = idxc(i, j)
            push!(I, c)
            push!(J, c)
            push!(V, 4.0)
            if i > 1
                push!(I, idxc(i - 1, j))
                push!(J, c)
                push!(V, -1.2)
            end
            if i < N
                push!(I, idxc(i + 1, j))
                push!(J, c)
                push!(V, -0.8)
            end
            if j > 1
                push!(I, idxc(i, j - 1))
                push!(J, c)
                push!(V, -0.9)
            end
            if j < N
                push!(I, idxc(i, j + 1))
                push!(J, c)
                push!(V, -1.1)
            end
        end
        return sparse(I, J, V, n, n)
    elseif family == "block"
        bs = max(2, min(8, N))
        nb = max(1, N ÷ bs)
        n = nb * bs
        I = Int[]
        J = Int[]
        V = Float64[]
        st = UInt64(0x123456789)
        for b in 1:nb
            o = (b - 1) * bs
            for j in 1:bs, i in 1:bs
                st = st * UInt64(0x5851f42d4c957f2d) + UInt64(0x14057b7ef767814f)
                v =
                    (Float64((st >> 11) & ((1 << 53) - 1)) / 9.007199254740992e15 - 0.5) *
                    0.1
                i == j && (v += 2.0)
                push!(I, o + i)
                push!(J, o + j)
                push!(V, v)
            end
        end
        return sparse(I, J, V, n, n)
    elseif family == "random"
        n = N
        I = Int[]
        J = Int[]
        V = Float64[]
        rng = UInt64(0x123456789abcdef)
        for j in 1:n
            for i in 1:n
                rng = rng * 6364136223846793005 + 1442695040888963407
                u = (rng >> 11) / 9007199254740992.0
                if u < 4.0 / n || i == j
                    rng = rng * 6364136223846793005 + 1442695040888963407
                    v = (rng >> 11) / 9007199254740992.0 - 0.5
                    push!(I, i)
                    push!(J, j)
                    push!(V, i == j ? 5.0 + v : v)
                end
            end
        end
        return sparse(I, J, V, n, n)
    elseif family == "kkt"
        nv = N * N
        n = nv + N
        I = Int[]
        J = Int[]
        V = Float64[]
        hidx = (i, j) -> (j - 1) * N + i
        for j in 1:N, i in 1:N
            c = hidx(i, j)
            push!(I, c)
            push!(J, c)
            push!(V, 4.0)
            if i > 1
                push!(I, hidx(i - 1, j))
                push!(J, c)
                push!(V, -1.0)
            end
            if i < N
                push!(I, hidx(i + 1, j))
                push!(J, c)
                push!(V, -1.0)
            end
            if j > 1
                push!(I, hidx(i, j - 1))
                push!(J, c)
                push!(V, -1.0)
            end
            if j < N
                push!(I, hidx(i, j + 1))
                push!(J, c)
                push!(V, -1.0)
            end
        end
        for k in 1:N, j in 1:N
            v = (k - 1) * N + j
            push!(I, v)
            push!(J, nv + k)
            push!(V, 1.0)
            push!(I, nv + k)
            push!(J, v)
            push!(V, 1.0)
        end
        return sparse(I, J, V, n, n)
    elseif family == "elastic"
        bs = 3
        B = [3.0 0.2 0.1; 0.2 3.0 0.15; 0.1 0.15 3.0]
        n = bs * N * N
        I = Int[]
        J = Int[]
        V = Float64[]
        node(i, j) = ((j - 1) * N + i - 1) * bs
        for j in 1:N, i in 1:N
            p = node(i, j)
            for c in 1:bs, r in 1:bs
                push!(I, p + r)
                push!(J, p + c)
                push!(V, 4.0 * B[r, c])
            end
            for (ni, nj) in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                (1 <= ni <= N && 1 <= nj <= N) || continue
                q = node(ni, nj)
                for c in 1:bs, r in 1:bs
                    push!(I, q + r)
                    push!(J, p + c)
                    push!(V, -B[r, c])
                end
            end
        end
        return sparse(I, J, V, n, n)
    elseif family == "banded"
        n = N
        bw = max(2, min(12, max(2, N ÷ 80)))
        I = Int[]
        J = Int[]
        V = Float64[]
        for j in 1:n
            push!(I, j)
            push!(J, j)
            push!(V, 2.0 * (bw + 1))
            for d in 1:bw
                if j + d <= n
                    push!(I, j + d)
                    push!(J, j)
                    push!(V, -1.0)
                end
                if j - d >= 1
                    push!(I, j - d)
                    push!(J, j)
                    push!(V, -1.0)
                end
            end
        end
        return sparse(I, J, V, n, n)
    elseif family == "dense_spd" || family == "dense_spd_180" || family == "dense_spd_200"
        nn = if family == "dense_spd_180"
            180
        elseif family == "dense_spd_200"
            200
        else
            N
        end
        return _dense_spd_matrix(nn)
    elseif family == "dense_indef_smf"
        return _dense_indef_smf_matrix(N)
    elseif family == "tall" || family == "wide"
        m, n = family == "tall" ? (2 * N, N) : (N, 2 * N)
        I = Int[]
        J = Int[]
        V = Float64[]
        for j in 1:n, i in 1:m
            if i == j || i == j + 1 || (abs(i - j) == 1 && (i + j) % 3 == 0)
                push!(I, i)
                push!(J, j)
                push!(V, i == j ? 4.0 : -1.0)
            end
        end
        return sparse(I, J, V, m, n)
    else
        error("unknown family $family")
    end
end

function read_cases(path::AbstractString)
    cases = NamedTuple[]
    lines = readlines(path)
    isempty(lines) && return cases
    for line in lines[2:end]
        isempty(strip(line)) && continue
        parts = split(chomp(line), '\t')
        length(parts) >= 4 || continue
        push!(
            cases,
            (
                label=String(parts[1]),
                family=String(parts[2]),
                N=parse(Int, parts[3]),
                factor=String(parts[4]),
            ),
        )
    end
    return cases
end
