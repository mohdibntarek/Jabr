# Dense factorizations (Mojo)

`Workspace` methods return factor structs with Julia-style accessors, solves,
reconstruction and determinants. Pivots and permutations are **0-based**.

## Entry points

| Call | Result |
|---|---|
| `ws.cholesky(a)` | `CholeskyFactor` |
| `ws.ldlt(a)` / `ws.ldlt(a, True)` | `LDLTFactor` (unpivoted when `True`) |
| `ws.lu(a)` | `LUFactor` |
| `ws.qr(a)` / `ws.qr(a, True)` | `QRFactor` (column-pivoted when `True`) |
| `ws.lq(a)` | `LQFactor` |
| `ws.eigen_sym(a)` / `ws.eigen_sym(a, True)` | `SymEigenFactor` (reads the upper triangle, or the lower when `True`) |
| `ws.eigen(a)` | `EigenFactor` (general matrix, complex results) |
| `ws.svd(a)` / `ws.svd(a, True)` | `SVDFactor` (thin, or full when `True`) |
| `ws.eigvals_sym(a)`, `ws.eigvals(a)`, `ws.svdvals(a)` | values only (no vectors computed) |

## Factor structs

- `CholeskyFactor`: `l()`, `u()`, `factors()`, `solve_mat`, `solve_vec`,
  `reconstruct`, `det`, `success`.
- `LUFactor`: `l()`, `u()`, `p()`, `ipiv()`, `factors()`, `solve_mat`,
  `solve_vec`, `reconstruct`, `det`.
- `QRFactor`: `q()`, `q_full()`, `r()`, `p()`, `tau()`, `factors()`,
  `solve_mat`, `solve_vec`, `reconstruct`, `det`.
- `LDLTFactor`: `l()`, `d_matrix()`, `p()`, `block2()`, `solve_mat`,
  `solve_vec`, `reconstruct`, `det`.
- `LQFactor`: `l()`, `q()`, `solve_mat`, `solve_vec`, `reconstruct`, `det`.
- `SymEigenFactor`: `values()` (ascending), `vectors()`, `hermitian()`
  (`True`), `reconstruct` (`V*diag(values)*V^T`), `success`.
- `EigenFactor`: complex results split into real and imaginary parts:
  `values_re()`, `values_im()`, `vectors_re()`, `vectors_im()`,
  `hermitian()` (`False`), and `reconstruct()`, which returns the
  `(real, imaginary)` parts of `V*diag(values)*inv(V)`.
- `SVDFactor`: `u()`, `s()` (descending), `vt()`, `v()`, `full()`,
  `reconstruct` (`U*diag(S)*Vt`), `success`.

```mojo
from jabr import Workspace, array

var spd = array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
var ws = Workspace(2)
var chol = ws.cholesky(spd)
print(chol.success(), chol.det())
var x = chol.solve_vec(List[Float64]([1.0, 2.0, 3.0]))
print(x, chol.reconstruct())

var wide = array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
var qr = ws.qr(wide, True)
print(len(qr.p()), qr.reconstruct())

var sym = ws.eigen_sym(spd)
print(sym.values(), sym.reconstruct())
var gen = ws.eigen(array([[0.0, -1.0], [1.0, 0.0]]))
print(gen.values_re(), gen.values_im())  # eigenvalues are +/- i
var svd = ws.svd(wide)
print(svd.s(), svd.u(), svd.vt())
```

## Solving and errors

`ws.solve(a, b)` and `ws.solve_vec(a, b)` use LU with partial pivoting.
`ws.solve_triangular`/`solve_triangular_vec` accept a `lower` flag. Factor
methods raise Mojo `Error` on invalid dimensions or failed solves; check
`success()` on factor objects to detect singularity or indefiniteness.

The eigen/SVD routines raise an `Error` when the iteration fails to converge;
test for that case with `is_no_convergence(e)` (exported from `jabr`).
Next: [NumPy-style API](numpy.md).

Next: [Numpy](numpy.md).
