# SparseArrays interop:
#
# - `Jabr.SparseMatrixCSC(S)` converts a SparseArrays matrix in O(nnz) (the
#   generic `AbstractMatrix` method would scan all m·n entries);
# - Jabr's factorization entry points throw on a SparseArrays matrix instead of
#   silently running the dense factorization on it;
# - tie-breakers between SparseArrays' `\` for sparse divisors and the
#   LinearAlgebra extension's `\` for Zig data on the right-hand side: Zig data
#   runs on Jabr (an `ArgumentError`, as sparse matrices aren't on Zig), other
#   data takes SparseArrays' method.
module JabrSparseArraysExt

using Jabr
using LinearAlgebra
using SparseArrays: AbstractSparseMatrixCSC, getcolptr, rowvals, nonzeros

# Same semantics as `Jabr.SparseMatrixCSC(A::AbstractMatrix)` (a copy that drops
# stored zeros), reading only the stored entries. The result goes through the
# validating raw constructor, so a malformed SparseArrays matrix (unsorted or
# duplicate rows) throws and points to `Jabr.canonicalize`.
function Jabr.SparseMatrixCSC(S::AbstractSparseMatrixCSC{T}) where {T}
    m, n = size(S)
    cp = getcolptr(S)
    rv = rowvals(S)
    nz = nonzeros(S)
    colptr = Vector{Int}(undef, n + 1)
    colptr[1] = 1
    rowval = Int[]
    nzval = T[]
    sizehint!(rowval, length(nz))
    sizehint!(nzval, length(nz))
    @inbounds for j in 1:n
        for p in cp[j]:(cp[j + 1] - 1)
            v = nz[p]
            iszero(v) && continue
            push!(rowval, Int(rv[p]))
            push!(nzval, v)
        end
        colptr[j + 1] = length(rowval) + 1
    end
    return Jabr.SparseMatrixCSC(m, n, colptr, rowval, nzval)
end

for f in (:cholesky, :ldlt, :bunchkaufman, :lu, :qr, :lq, :factorize)
    msg =
        "Jabr.$f does not take a SparseArrays matrix (it would run the dense " *
        "factorization); convert it with `Jabr.SparseMatrixCSC(A)` for the sparse " *
        "factorization, or pass `Matrix(A)` for the dense one"
    @eval Jabr.$f(::AbstractSparseMatrixCSC; kwargs...) = throw(ArgumentError($msg))
    # A `Jabr.symmetric`/`Jabr.hermitian` view of a SparseArrays matrix would
    # also run the dense factorization.
    vmsg =
        "Jabr.$f does not take a Jabr.symmetric/Jabr.hermitian view of a SparseArrays " *
        "matrix (it would run the dense factorization); wrap `Jabr.SparseMatrixCSC(A)` " *
        "for the sparse factorization, or `Matrix(A)` for the dense one"
    for V in (:(Jabr.SymmetricView), :(Jabr.HermitianView))
        @eval Jabr.$f(::$V{<:Any,<:AbstractSparseMatrixCSC}; kwargs...) =
            throw(ArgumentError($vmsg))
    end
end

for S in (
    AbstractSparseMatrixCSC,
    Transpose{<:Any,<:AbstractSparseMatrixCSC},
    Adjoint{<:Any,<:AbstractSparseMatrixCSC},
)
    @eval begin
        Base.:\(B::$S, A::Jabr._ZigData) = Jabr._ldiv_other(B, A)
        Base.:\(B::$S, x::Jabr._ZigVec) = Jabr._tri_solve(B, x)
    end
end

end # module JabrSparseArraysExt
