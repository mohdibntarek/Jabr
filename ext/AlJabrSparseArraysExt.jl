# SparseArrays.jl interoperability for AlJabr sparse matrices.
#
# `AlJabr.SparseMatrixCSC(A::SparseArrays.AbstractSparseMatrixCSC)` converts at
# O(nnz) cost (no O(m·n) scan). With `copy = false`, a concrete canonical
# `SparseArrays.SparseMatrixCSC{Tv,Int}` with strictly sorted columns is wrapped
# zero-copy (the arrays remain GC-reachable through both wrappers). The default
# `copy = true` copies the arrays.
#
# `SparseArrays.SparseMatrixCSC(A::AlJabr.SparseMatrixCSC; copy=false)` and
# `SparseArrays.sparse(A)` share the sparse-backed CSC arrays; pass `copy = true`
# for an independent copy. Dense-backed AlJabr matrices are always copied via
# `Matrix(A)` with exact zeros dropped.

module AlJabrSparseArraysExt

import AlJabr
using SparseArrays

function _columns_strictly_sorted(colptr::Vector{Int}, rowval::Vector{Int}, n::Int)
    @inbounds for j in 1:n
        c0 = colptr[j]
        c1 = colptr[j + 1] - 1
        c0 < c1 || continue
        prev = rowval[c0]
        for p in (c0 + 1):c1
            r = rowval[p]
            r > prev || return false
            prev = r
        end
    end
    return true
end

function _copy_to_aljabr_csc(A::SparseArrays.SparseMatrixCSC{Tv}, n::Int) where {Tv}
    colptr = A.colptr isa Vector{Int} ? copy(A.colptr) : collect(Int, A.colptr)
    rowval = A.rowval isa Vector{Int} ? copy(A.rowval) : collect(Int, A.rowval)
    nzval = Vector{Tv}(A.nzval)
    return AlJabr.SparseMatrixCSC{Tv}(A.m, n, colptr, rowval, nzval)
end

function _to_aljabr_csc(A::SparseArrays.SparseMatrixCSC{Tv}; copy::Bool=true) where {Tv}
    if !copy &&
       A.colptr isa Vector{Int} && A.rowval isa Vector{Int} &&
       A.nzval isa Vector{Tv} &&
       _columns_strictly_sorted(A.colptr, A.rowval, A.n)
        return AlJabr.SparseMatrixCSC{Tv}(A.m, A.n, A.colptr, A.rowval, A.nzval)
    end
    return _copy_to_aljabr_csc(A, A.n)
end

function _to_aljabr_csc(
    A::SparseArrays.AbstractSparseMatrixCSC{Tv}; copy::Bool=true
) where {Tv}
    S = SparseArrays.sparse(A)
    S isa SparseArrays.SparseMatrixCSC ||
        throw(ArgumentError("SparseArrays.sparse(A) did not return a SparseMatrixCSC"))
    return _to_aljabr_csc(S; copy=copy)
end

"""
    AlJabr.SparseMatrixCSC(A::SparseArrays.AbstractSparseMatrixCSC; copy = true)

Convert a SparseArrays sparse matrix to `AlJabr.SparseMatrixCSC` in O(nnz).
With `copy = false`, a concrete `SparseArrays.SparseMatrixCSC{Tv,Int}` with
sorted, duplicate-free columns is wrapped without copying its arrays.
"""
function AlJabr.SparseMatrixCSC(
    A::SparseArrays.SparseMatrixCSC{Tv}; copy::Bool=true
) where {Tv}
    return _to_aljabr_csc(A; copy=copy)
end

function AlJabr.SparseMatrixCSC(
    A::SparseArrays.AbstractSparseMatrixCSC{Tv}; copy::Bool=true
) where {Tv}
    return _to_aljabr_csc(A; copy=copy)
end

"""
    SparseArrays.SparseMatrixCSC(A::AlJabr.SparseMatrixCSC; copy = true)

Convert an `AlJabr.SparseMatrixCSC` to `SparseArrays.SparseMatrixCSC`. For a
sparse-backed AlJabr matrix, `copy = false` shares the `colptr`, `rowval`, and
`nzval` vectors.
"""
function SparseArrays.SparseMatrixCSC(
    A::AlJabr.SparseMatrixCSC{T}; copy::Bool=true
) where {T}
    A.dense && return SparseArrays.sparse(Matrix(A))
    if copy
        return SparseArrays.SparseMatrixCSC{T,Int}(
            A.m, A.n, copy(A.colptr), copy(A.rowval), copy(A.nzval)
        )
    end
    return SparseArrays.SparseMatrixCSC{T,Int}(A.m, A.n, A.colptr, A.rowval, A.nzval)
end

function SparseArrays.sparse(A::AlJabr.SparseMatrixCSC)
    return SparseArrays.SparseMatrixCSC(A; copy=false)
end

SparseArrays.issparse(::AlJabr.SparseMatrixCSC) = true
SparseArrays.nnz(A::AlJabr.SparseMatrixCSC) = AlJabr.nnz(A)
SparseArrays.indtype(::AlJabr.SparseMatrixCSC) = Int

function SparseArrays.nonzeros(A::AlJabr.SparseMatrixCSC)
    A.dense && throw(ArgumentError(
        "nonzeros is only a storage view for sparse-backed AlJabr.SparseMatrixCSC"
    ))
    return A.nzval
end

function SparseArrays.rowvals(A::AlJabr.SparseMatrixCSC)
    A.dense && throw(ArgumentError(
        "rowvals is only a storage view for sparse-backed AlJabr.SparseMatrixCSC"
    ))
    return A.rowval
end

function SparseArrays.getcolptr(A::AlJabr.SparseMatrixCSC)
    A.dense && throw(ArgumentError(
        "getcolptr is only a storage view for sparse-backed AlJabr.SparseMatrixCSC"
    ))
    return A.colptr
end

function SparseArrays.nzrange(A::AlJabr.SparseMatrixCSC, j::Integer)
    A.dense && throw(ArgumentError(
        "nzrange is only defined for sparse-backed AlJabr.SparseMatrixCSC"
    ))
    return A.colptr[j]:(A.colptr[j + 1] - 1)
end

function SparseArrays.findnz(A::AlJabr.SparseMatrixCSC)
    A.dense && return SparseArrays.findnz(SparseArrays.SparseMatrixCSC(A))
    I = copy(A.rowval)
    V = copy(A.nzval)
    J = Vector{Int}(undef, length(I))
    k = 1
    @inbounds for j in 1:A.n
        for _ in A.colptr[j]:(A.colptr[j + 1] - 1)
            J[k] = j
            k += 1
        end
    end
    return I, J, V
end

end # module AlJabrSparseArraysExt
