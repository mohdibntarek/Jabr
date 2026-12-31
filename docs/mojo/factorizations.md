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
```

## Solving and errors

`ws.solve(a, b)` and `ws.solve_vec(a, b)` use LU with partial pivoting.
`ws.solve_triangular`/`solve_triangular_vec` accept a `lower` flag. Factor
methods raise Mojo `Error` on invalid dimensions or failed solves; check
`success()` on factor objects to detect singularity or indefiniteness.

Next: [NumPy-style API](numpy.md).

Next: [Numpy](numpy.md).
