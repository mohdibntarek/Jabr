# Tie-breakers between SparseArrays' `\` for sparse divisors and the
# LinearAlgebra extension's `\` for Zig data on the right-hand side: Zig data
# runs on Jabr (an `ArgumentError`, as sparse matrices aren't on Zig), other
# data takes SparseArrays' method.
module JabrSparseArraysExt

using Jabr
using LinearAlgebra
using SparseArrays: AbstractSparseMatrixCSC

for S in (
    AbstractSparseMatrixCSC,
    Transpose{<:Any,<:AbstractSparseMatrixCSC},
    Adjoint{<:Any,<:AbstractSparseMatrixCSC},
)
    @eval begin
        Base.:\(B::$S, A::Jabr._ZigData) = Jabr._ldiv_other(B, A)
        Base.:\(B::$S, x::Jabr.Zig.LayoutVector) = Jabr._tri_solve(B, x)
    end
end

end # module JabrSparseArraysExt
