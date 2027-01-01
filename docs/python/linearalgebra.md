# Julia `LinearAlgebra`-inspired API

Besides the NumPy-style top-level functions, `jabr.LinearAlgebra` provides a
Julia `LinearAlgebra`-inspired layer over the same Zig kernels:

```python
import numpy as np
import jabr
from jabr import LinearAlgebra as LA

A = LA.Matrix([[4.0, 1.0], [1.0, 3.0]])
b = LA.Matrix([1.0, 2.0])
F = LA.cholesky(A)       # returns CholeskyFactor (not an ndarray)
x = F.solve(b)           # Python has no `\` operator; use solve/F.solve
assert np.allclose(F.L @ F.L.T, A)
assert np.allclose(A * x, b)   # Matrix `*` is matrix multiplication
```

## Mapping from Julia

| Julia | Python (`jabr.LinearAlgebra` / `jabr`) |
|---|---|
| `A * B` | `LA.Matrix(A) * B` (`@` also works on all Jabr arrays). |
| `A \ b` | `F.solve(b)` / `LA.solve(A, b)` / `A.solve(b)` (no `\` operator syntax in Python). |
| `A / B` | `LA.Matrix(A) / B` or `jabr.rdiv(copy(A), B)`. |
| `A'`, `transpose(A)`, `adjoint(A)` | `A.H`, `A.T`, `LA.transpose(A)`, `LA.adjoint(A)`. |
| `cholesky(A)` | `LA.cholesky(A)` -> `CholeskyFactor` (top-level `jabr.cholesky` returns an array). |
| `lu(A)`, `qr(A)`, `lq(A)` | `LA.lu(A)`, `LA.qr(A)`, `LA.lq(A)` -> factor objects. |
| `eigen(A)`, `eigvals(A)` | `LA.eigen(A)` -> `EigenFactor`, `LA.eigvals(A)`; `Symmetric`/`Hermitian` (or packed) views or `hermitian=True` use the Hermitian solver, other matrices the general one. |
| `svd(A)`, `svdvals(A)` | `LA.svd(A)` -> thin `SVDFactor` (`full=True` for square factors), `LA.svdvals(A)`. |
| `ldlt(A)`, `bunchkaufman(A)` | `LA.ldlt(A)`, `LA.bunchkaufman(A)` -> `LDLTFactor`. |
| `factorize(A)` | `LA.factorize(A)` -> `CholeskyFactor`, `LDLTFactor`, `LUFactor` or `TriangularFactor`. |
| `mul!(C, A, B, α, β)` | `jabr.mul(C, A, B, alpha=α, beta=β)` (Python identifiers cannot use `!`). |
| `ldiv!(A, B)` | `jabr.ldiv(A, B)` or `jabr.ldiv(A, B, out=Y)`. |
| `rdiv!(A, B)` | `jabr.rdiv(A, B)` or `jabr.rdiv(A, B, out=Y)`. |
| `lmul!(A, B)`, `rmul!(A, B)` | `LA.lmul(A, B)`, `LA.rmul(A, B)` for a scalar or `Triangular` view (TRMM in place); a general matrix raises. |
| `dot(x, y)` | `LA.dot(x, y)` conjugates the first argument; NumPy-style `jabr.dot` does not (`jabr.vdot` conjugates). |
| `logabsdet(A)` | `jabr.logabsdet(A)` -> `(logabs, sign)` (Julia tuple order). |
| `logdet(A)` | `jabr.logdet(A)`; raises `ValueError` for negative real determinants. |
| `tr(A)`, `norm`, `normalize`, `opnorm` | `jabr.tr`, `jabr.norm`, `jabr.normalize`, `jabr.opnorm`. |
| `Symmetric`, `Hermitian`, `UpperTriangular`, `LowerTriangular`, `UnitUpperTriangular`, `UnitLowerTriangular` | The same classes in `jabr` / `jabr.LinearAlgebra`. |
| `issymmetric`, `ishermitian`, `istriu`, `istril`, `isdiag`, `isposdef` | The same predicates in `jabr.LinearAlgebra`. |

Julia's `dot` conjugates its first argument; the NumPy-style `jabr.dot`
matches `numpy.dot` (unconjugated) and `jabr.vdot` conjugates. Factor solve
methods accept `trans="N"`, `"T"`, `"C"` or `"J"`, and `ldiv(..., out=...)`
writes into a separate output array without mutating the right-hand side when
`out` is distinct.

Only kernels implemented in Jabr's Zig library are exposed: dense BLAS levels
1–3, structured/band/packed operations, Cholesky, LDLᵀ/Bunch–Kaufman, LU, QR,
LQ and their solves, and symmetric/Hermitian and general eigendecompositions
and SVDs. Schur and generalized eigenproblems are not part of Jabr and are not
faked by the Python layer.

## Structured views and packed storage

Structured wrappers carry structure metadata into the Zig kernels. They are
zero-copy over their dense base buffer (`.data`) and materialize a dense copy
only in `.to_numpy()`:

```python
import numpy as np
import jabr

A = np.array([[4.0, 1.0], [1.0, 3.0]])
H = np.array([[2.0, 1.0 + 1.0j], [1.0 - 1.0j, 3.0]])
S = jabr.Symmetric(A, uplo="U")
T = jabr.UpperTriangular(np.triu(A))
P = jabr.PackedSymmetric(A, uplo="U")       # BLAS column-packed triangle
PH = jabr.PackedHermitian(H, uplo="U")      # complex Hermitian
PT = jabr.PackedTriangular(np.triu(A), n=2, uplo="U")

# Dispatch: Symmetric/Hermitian -> SYMM/HEMM, triangular -> TRMM/TRSM,
# packed -> SPMM/TPMM/TPSM, and their vector/matrix products -> SYMV/TRMV/SPMV/TPMV.
assert np.allclose(S @ A, A @ A)
assert np.allclose(T @ A, np.triu(A) @ A)
assert np.allclose(P @ A, A @ A)
assert np.allclose(jabr.solve(T, T @ A), A, atol=1e-12)
assert np.allclose(jabr.CholeskyFactor(S).reconstruct(), A)
```

`Triangular` views support `.T` (transpose), `.H` (adjoint), `.conj()`, and an
explicit `unit_diagonal=True` or the `UnitUpperTriangular`/
`UnitLowerTriangular` classes. `Packed*` constructors accept either a dense
square matrix (from which the selected triangle is packed) or a flat
column-packed array plus `n`.

`Symmetric`, `Hermitian` and their packed forms also support `.T`, `.H` and
`.conj()`, returning the same kind of view (`Hermitian(A).T` is
`Hermitian(conj(A))`). For complex data that view is over a conjugated copy,
so later writes to `A` do not show through it; for real data it is the
original view.

## In-place operations and workspaces

- `jabr.mul(C, A, B, alpha=1, beta=0)` performs `C <- alpha*A*B + beta*C` in
  place (`C` writable) and returns `C`.
- `jabr.ldiv(A, B, out=None, alpha=1, trans="N")` solves
  `op(A) X = alpha B`; with `out=None` it overwrites `B`, otherwise writes to
  `out` and leaves `B` unchanged.
- `jabr.rdiv(X, A, out=None, alpha=1, trans="N")` solves
  `X op(A) = alpha X` (right division).
- An overwritten `B`/`X` (`out=None`) must already have the dtype the
  operands promote to; otherwise `InvalidArgument` is raised and the array is
  left unchanged, rather than narrowing the solution into it.
- All accept `threads=`/`workspace=`; `jabr.blas` exposes the explicit BLAS
  level 1–3 routines.

The Julia-inspired layer follows Julia's `LinearAlgebra` conventions and
Jabr's own Julia/Zig API.
